"""Compile the generated building model for the released BOPTEST worker."""

import argparse
import json
import os
import subprocess
import tarfile
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

COMPILER = (
    "openmodelica/openmodelica:v1.27.1-minimal@"
    "sha256:ac9a0223e69b8055d444b42f58ccb9680342b56848c68b81385bf83d7c0ba824"
)
BUILD_IMAGE = "sims-fmu-build"
STANDARD_SOURCE = "https://codeload.github.com/modelica/ModelicaStandardLibrary/tar.gz"
STANDARD_COMMIT = "6626538a236a34a390655b55d5e8c906bfe31772"
STANDARD_DIGEST = "b9bbf58b68116d2d32639fe8acd0bb5618042bef806d37721ccfd074e87395a0"
BUILDINGS_SOURCE = "https://codeload.github.com/lbl-srg/modelica-buildings/tar.gz"
BUILDINGS_COMMIT = "560c8e4337169b95d6570716784ff0bff5d7ad4e"
BUILDINGS_DIGEST = "2ce483240f51516a6129e839d6cf6ffc85199f485a8437b75e2e376f94d12a98"
MODEL_NAME = "BuildingModel.mo"
FMU_NAME = "wrapped.fmu"
SIGNAL_MAP_NAME = "signal_map.json"
BINARY_NAME = "binaries/linux64/wrapped.so"
RESOURCE_NAMES = ("resources/config.json", "resources/days.json", "resources/kpis.json")
REQUIRED_FILES = (MODEL_NAME, SIGNAL_MAP_NAME, *RESOURCE_NAMES)
COMPILE = """
loadFile("/standard/Complex.mo", uses=false);
loadFile("/standard/ModelicaServices/package.mo", uses=false);
loadFile("/standard/Modelica/package.mo", uses=false);
loadFile("/buildings/Buildings/package.mo", uses=false);
loadFile("/source/BuildingModel.mo", uses=false);
getErrorString();
buildModelFMU(BuildingModel, version="2.0", fmuType="cs", fileNamePrefix="wrapped");
getErrorString();
""".lstrip()
REBUILD = (
    "cmake -S sources -B /tmp/build -D RUNTIME_DEPENDENCIES_LEVEL=none && "
    "cmake --build /tmp/build --parallel 2 --target install"
)


def checksum(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def library_archive(cache: Path, source: str, commit: str, digest: str, package: str) -> Path:
    archive = cache / f"{package}.tar.gz"
    if not archive.exists():
        with TemporaryDirectory(dir=cache) as directory:
            download = Path(directory) / archive.name
            with urlopen(f"{source}/{commit}", timeout=120) as response, download.open("wb") as file:
                while block := response.read(1024 * 1024):
                    file.write(block)
            if checksum(download) != digest:
                raise ValueError(f"The downloaded {package} archive does not match its checksum.")
            download.replace(archive)
    if checksum(archive) != digest:
        raise ValueError(f"The saved {package} archive does not match its checksum.")
    return archive


def run_docker(image: str, mounts: list[str], directory: str, command: list[str]) -> None:
    options = [
        "docker", "run", "--rm", "--network", "none", "--platform", "linux/amd64",
        "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", directory, "--env", "HOME=/tmp",
    ]
    for mount in mounts:
        options.extend(("--volume", mount))
    subprocess.run([*options, image, *command], check=True)


def check_signals(archive: ZipFile, signal_map: Path) -> None:
    document = ElementTree.fromstring(archive.read("modelDescription.xml"))
    if document.get("fmiVersion") != "2.0" or document.find("CoSimulation") is None:
        raise ValueError("The FMU must use FMI 2.0 Co-Simulation.")
    mapping = json.loads(signal_map.read_bytes())
    inputs = {point["point"]: ("Real", point["unit"]) for point in mapping["inputs"]}
    inputs.update(
        (point["activation_point"], ("Boolean", None)) for point in mapping["inputs"]
    )
    outputs = {point["point"]: ("Real", point["unit"]) for point in mapping["measurements"]}
    if any(
        not point["point"].endswith("_u")
        or point["applied_point"] != f"{point['point'][:-2]}_y"
        for point in mapping["inputs"]
    ):
        raise ValueError("BOPTEST input and applied value points must share a name.")
    # BOPTEST reads each applied control value from the matching output point.
    outputs.update(
        (point["applied_point"], ("Real", point["unit"])) for point in mapping["inputs"]
    )
    input_limits = {
        point["point"]: (point["min"], point["max"], point["normal"]) for point in mapping["inputs"]
    }
    for direction, expected in (("input", inputs), ("output", outputs)):
        variables = {
            item.attrib["name"]: item[0]
            for item in document.findall("./ModelVariables/ScalarVariable")
            if item.get("causality") == direction
        }
        if {name: (item.tag, item.get("unit")) for name, item in variables.items()} != expected:
            raise ValueError(f"The FMU {direction} points differ from the signal map.")
        if direction == "input":
            for name, limits in input_limits.items():
                values = tuple(float(variables[name].attrib[key]) for key in ("min", "max", "start"))
                if values != limits:
                    raise ValueError(f"The limits or starting value for {name} differ.")


def pack(original: Path, binary: Path, source: Path, target: Path) -> None:
    with ZipFile(original) as archive, ZipFile(target, "w", ZIP_DEFLATED) as result:
        for entry in archive.infolist():
            if entry.filename in RESOURCE_NAMES:
                raise ValueError(f"The FMU already contains {entry.filename}.")
            content = binary.read_bytes() if entry.filename == BINARY_NAME else archive.read(entry)
            result.writestr(entry, content)
        for name in RESOURCE_NAMES:
            entry = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            result.writestr(entry, (source / name).read_bytes())


def build(source: Path, output: Path, cache: Path) -> Path:
    manifest = json.loads((source / "build_files.json").read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output) as directory:
        work = Path(directory)
        checked_source = work / "source"
        for name in REQUIRED_FILES:
            data = (source / name).read_bytes()
            if sha256(data).hexdigest() != manifest["files"].get(name):
                raise ValueError(f"{name} does not match the build files record.")
            path = checked_source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        cache.mkdir(parents=True, exist_ok=True)
        standard_archive = library_archive(
            cache, STANDARD_SOURCE, STANDARD_COMMIT, STANDARD_DIGEST, "ModelicaStandardLibrary"
        )
        buildings_archive = library_archive(
            cache, BUILDINGS_SOURCE, BUILDINGS_COMMIT, BUILDINGS_DIGEST, "modelica-buildings"
        )
        for archive_path in (standard_archive, buildings_archive):
            with tarfile.open(archive_path) as contents:
                contents.extractall(work, filter="data")
        standard = work / f"ModelicaStandardLibrary-{STANDARD_COMMIT}"
        buildings = work / f"modelica-buildings-{BUILDINGS_COMMIT}"
        subprocess.run(
            ["docker", "build", "--platform", "linux/amd64", "-t", BUILD_IMAGE,
             str(Path(__file__).resolve().parent)],
            check=True,
        )
        (work / "compile.mos").write_text(COMPILE, encoding="utf-8")
        run_docker(
            COMPILER,
            [f"{standard}:/standard:ro", f"{buildings}:/buildings:ro",
             f"{checked_source}:/source:ro", f"{work}:/output"],
            "/output", ["omc", "compile.mos"],
        )
        original = work / FMU_NAME
        if not original.is_file():
            raise ValueError("OpenModelica did not write the FMU.")
        extracted = work / "model"
        with ZipFile(original) as archive:
            check_signals(archive, checked_source / SIGNAL_MAP_NAME)
            if BINARY_NAME not in archive.namelist():
                raise ValueError("The FMU has no Linux shared library.")
            archive.extractall(extracted)
        # Rebuild OpenModelica's exported C with the worker's older system libraries.
        run_docker(BUILD_IMAGE, [f"{extracted}:/model"], "/model", ["sh", "-eu", "-c", REBUILD])
        packed = work / "packed.fmu"
        pack(original, extracted / BINARY_NAME, checked_source, packed)
        with ZipFile(packed) as archive:
            if archive.testzip() is not None:
                raise ValueError("The packaged FMU could not be read back.")
        fmu = packed.replace(output / FMU_NAME)
    record = {
        "compiler": COMPILER,
        "standard_library_commit": STANDARD_COMMIT,
        "buildings_library_commit": BUILDINGS_COMMIT,
        "building_hash": manifest["building_hash"],
        "source_files": {name: manifest["files"][name] for name in REQUIRED_FILES},
        "fmu_checksum": checksum(fmu),
    }
    (output / "build_result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return fmu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory written by the building model command")
    parser.add_argument("output", type=Path, help="New directory for the FMU and build result")
    parser.add_argument("--cache", type=Path, required=True, help="Directory for the pinned libraries")
    args = parser.parse_args()
    try:
        path = build(args.source.resolve(), args.output.resolve(), args.cache.resolve())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(path)


if __name__ == "__main__":
    main()
