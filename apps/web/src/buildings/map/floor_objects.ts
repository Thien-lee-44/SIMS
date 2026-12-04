import { SceneMount, ShapeKind, type Point3, type SceneObject } from "./scene_file";

type FaceColors = [string, string, string];

export type Drawing = {
  box(position: Point3, size: Point3, colors: FaceColors): void;
  line(points: Point3[], color: string, width?: number): void;
  polygon(points: Point3[], fill: string, stroke?: string): void;
};

const steel: FaceColors = ["#7895b5", "#35506f", "#516e91"];
const darkSteel: FaceColors = ["#465f80", "#182e4a", "#2a4466"];
const lightSteel: FaceColors = ["#f0f6f8", "#a7becb", "#d0dee6"];
const blue: FaceColors = ["#78aabc", "#4c798e", "#6498ad"];
const teal: FaceColors = ["#84bdbd", "#417681", "#619ca4"];
const wood: FaceColors = ["#dabb91", "#ad7955", "#c79b70"];
const darkWood: FaceColors = ["#a77d60", "#786050", "#987456"];
const exitFrame: FaceColors = ["#83aaa4", "#3b6b68", "#5c8a86"];
const exitLeaf: FaceColors = ["#bcd3c8", "#68928a", "#91b4a9"];
const glass: FaceColors = ["#8bb8c8", "#3e657a", "#648fa4"];
const brass: FaceColors = ["#ebd5a5", "#bba171", "#d8bb85"];
const alarmRed: FaceColors = ["#cf7772", "#904d55", "#b95d60"];

function alongSize(draw: Drawing, [width, height, depth]: Point3): Drawing {
  function metres([x, y, z]: Point3): Point3 {
    return [x * width, y * height, z * depth];
  }

  return {
    box: (position, size, colors) => draw.box(metres(position), metres(size), colors),
    line: (points, color, width) => draw.line(points.map(metres), color, width),
    polygon: (points, fill, stroke) => draw.polygon(points.map(metres), fill, stroke),
  };
}

function door(draw: Drawing, isExit: boolean): void {
  const frame = isExit ? exitFrame : darkWood;
  const leaf = isExit ? exitLeaf : wood;
  draw.box([-0.465, 0, 0], [0.07, 1, 1], frame);
  draw.box([0.465, 0, 0], [0.07, 1, 1], frame);
  draw.box([0, 0.952, 0], [0.86, 0.048, 1], frame);
  draw.box([0, 0.008, 0], [0.85, 0.942, 0.58], leaf);
  if (isExit) {
    draw.box([0, 0.438, 0.365], [0.69, 0.038, 0.145], lightSteel);
    draw.box([0, 0.69, 0.34], [0.39, 0.124, 0.10], glass);
  } else {
    draw.line([[-0.34, 0.09, 0.294], [0.33, 0.09, 0.294], [0.33, 0.87, 0.294], [-0.34, 0.87, 0.294], [-0.34, 0.09, 0.294]], "#9c704f", 0.8);
    draw.box([0.32, 0.445, 0.335], [0.065, 0.073, 0.088], darkWood);
    draw.box([0.275, 0.476, 0.42], [0.14, 0.022, 0.13], brass);
  }
}

function desk(draw: Drawing): void {
  for (const x of [-0.42, 0.42]) {
    for (const z of [-0.38, 0.38]) {
      draw.box([x, 0, z], [0.043, 0.69, 0.075], darkSteel);
    }
  }
  draw.box([0, 0.68, 0], [1, 0.065, 1], wood);
  draw.box([0.025, 0.746, -0.205], [0.22, 0.027, 0.16], darkSteel);
  draw.box([0.025, 0.769, -0.225], [0.048, 0.145, 0.075], steel);
  draw.box([0.025, 0.825, -0.225], [0.45, 0.175, 0.075], darkSteel);
  draw.polygon([[-0.179, 0.847, -0.185], [0.229, 0.847, -0.185], [0.229, 0.98, -0.185], [-0.179, 0.98, -0.185]], "#83aab7");
  draw.line([[-0.155, 0.954, -0.183], [-0.012, 0.954, -0.183]], "#c5d9df", 0.8);
  draw.box([0.022, 0.746, 0.20], [0.32, 0.025, 0.155], lightSteel);
  draw.box([0.245, 0.747, 0.20], [0.055, 0.031, 0.092], blue);
  draw.box([-0.327, 0.746, 0.07], [0.142, 0.012, 0.26], lightSteel);
}

function chair(draw: Drawing): void {
  for (let leg = 0; leg < 5; leg += 1) {
    const angle = leg * 2 * Math.PI / 5;
    const x = 0.42 * Math.sin(angle);
    const z = 0.42 * Math.cos(angle);
    draw.line([[0, 0.088, 0], [x, 0.088, z]], "#536c7e", 2.4);
    draw.box([x, 0, z], [0.09, 0.075, 0.09], darkSteel);
  }
  draw.box([0, 0.055, 0], [0.10, 0.365, 0.10], steel);
  draw.box([0, 0.409, 0.045], [0.80, 0.092, 0.72], blue);
  draw.box([0, 0.405, -0.32], [0.13, 0.26, 0.10], darkSteel);
  draw.box([0, 0.588, -0.35], [0.78, 0.412, 0.125], blue);
  draw.line([[-0.32, 0.93, -0.284], [0.32, 0.93, -0.284]], "#bcdbe3");
  for (const x of [-0.425, 0.425]) {
    draw.box([x, 0.45, 0.03], [0.058, 0.17, 0.075], darkSteel);
    draw.box([x, 0.613, 0.015], [0.13, 0.042, 0.53], darkSteel);
  }
}

function cabinet(draw: Drawing): void {
  draw.box([0, 0, 0], [0.92, 0.07, 0.87], darkSteel);
  draw.box([0, 0.07, 0], [1, 0.90, 0.94], steel);
  draw.box([0, 0.97, 0], [1, 0.03, 0.96], lightSteel);
  for (const x of [-0.235, 0.235]) {
    draw.box([x, 0.11, 0.473], [0.45, 0.825, 0.029], blue);
  }
  for (const x of [-0.065, 0.065]) {
    draw.box([x, 0.43, 0.493], [0.026, 0.165, 0.012], lightSteel);
  }
}

function visitorChair(draw: Drawing): void {
  for (const x of [-0.34, 0.34]) {
    for (const z of [-0.33, 0.33]) {
      draw.box([x, 0, z], [0.075, 0.46, 0.08], darkWood);
    }
    draw.box([x, 0.40, -0.35], [0.08, 0.44, 0.08], darkWood);
  }
  draw.box([0, 0.42, 0], [0.83, 0.095, 0.79], teal);
  draw.box([0, 0.66, -0.33], [0.82, 0.34, 0.14], teal);
}

function sideTable(draw: Drawing): void {
  draw.box([0, 0, 0], [0.66, 0.075, 0.62], darkSteel);
  draw.box([0, 0.075, 0], [0.14, 0.81, 0.14], darkSteel);
  draw.box([0, 0.88, 0], [1, 0.085, 0.96], wood);
  draw.box([0.07, 0.968, -0.03], [0.31, 0.032, 0.27], lightSteel);
}

function airHandler(draw: Drawing): void {
  const housing: FaceColors = ["#a4c6d0", "#6b929e", "#87acb7"];
  const rearWall: FaceColors = ["#bfd1db", "#afd3db", "#9dbbc7"];
  draw.box([0, 0, 0], [1, 0.105, 1], darkSteel);
  draw.box([0, 0.105, -0.47], [0.91, 0.80, 0.06], rearWall);
  for (const x of [-0.46, 0.46]) {
    for (const z of [-0.46, 0.46]) {
      draw.box([x, 0.09, z], [0.08, 0.90, 0.08], housing);
    }
    draw.box([x, 0.90, 0], [0.08, 0.10, 0.92], teal);
  }
  // The framed opening leaves the map's fan and coil visible.
  draw.box([0, 0.90, -0.455], [0.88, 0.10, 0.09], teal);
  draw.box([0, 0.90, 0.455], [0.88, 0.10, 0.09], teal);
  draw.box([0.34, 0.13, 0.465], [0.20, 0.18, 0.05], steel);
  draw.line([[0.266, 0.258, 0.492], [0.417, 0.258, 0.492]], "#4e7381");
}

function airOutlet(draw: Drawing): void {
  draw.box([0, 0.17, 0], [1, 0.64, 1], steel);
  draw.box([0, 0.81, 0], [0.86, 0.19, 0.84], lightSteel);
  draw.box([0, 0, 0], [0.88, 0.20, 0.83], darkSteel);
  for (const z of [-0.32, -0.16, 0, 0.16, 0.32]) {
    draw.line([[-0.322, 1, z], [0.322, 1, z]], "#6e939e", 1.3);
    draw.line([[-0.32, 0.02, z], [0.32, 0.02, z]], "#b3c8d4", 1.25);
  }
  for (const y of [0.3, 0.44, 0.58]) {
    draw.line([[-0.28, y, 0.5], [0.28, y, 0.5]], "#6e939e", 0.9);
  }
}

function circle(y: number, z: number, radius: number): Point3[] {
  return Array.from({ length: 20 }, (_, place) => {
    const angle = place * 2 * Math.PI / 20;
    return [radius * Math.cos(angle), y + radius * Math.sin(angle), z];
  });
}

function supplyFan(draw: Drawing): void {
  draw.box([0, 0.012, 0], [0.86, 0.965, 0.64], darkSteel);
  draw.polygon(circle(0.5, 0.324, 0.426), "#c7dce3", "#648596");
  draw.polygon(circle(0.5, 0.329, 0.354), "#395467");
  for (let blade = 0; blade < 5; blade += 1) {
    const angle = blade * 2 * Math.PI / 5;
    const point = (radius: number, turn: number): Point3 => [
      radius * Math.cos(angle + turn), 0.5 + radius * Math.sin(angle + turn), 0.335,
    ];
    draw.polygon([point(0.08, -0.1), point(0.29, -0.16), point(0.34, 0.37), point(0.14, 0.6)], "#89aebd");
  }
  draw.polygon(circle(0.5, 0.343, 0.082), "#deeaef");
}

function coolingCoil(draw: Drawing): void {
  draw.box([0, 0.012, 0], [0.95, 0.96, 0.66], steel);
  draw.box([0, 0.09, 0.343], [0.76, 0.81, 0.06], darkSteel);
  for (const y of [0.15, 0.27, 0.39, 0.51, 0.63, 0.75, 0.87]) {
    draw.line([[-0.357, y, 0.377], [0.357, y, 0.377]], "#be8e70", 1.25);
  }
  for (const x of [-0.23, 0, 0.23]) {
    draw.line([[x, 0.11, 0.378], [x, 0.882, 0.378]], "#91b1c2", 0.7);
  }
}

function sensor(draw: Drawing, measuresAirflow: boolean): void {
  draw.box([0, 0, 0], [1, 0.84, 0.89], measuresAirflow ? teal : lightSteel);
  draw.box([0, 0.84, 0], [0.88, 0.16, 0.78], lightSteel);
  const grilleZ = 0.446;
  if (measuresAirflow) {
    for (const y of [0.23, 0.46, 0.69]) {
      draw.line([[-0.29, y, grilleZ], [0.29, y, grilleZ]], "#284a59", 1.1);
    }
  } else {
    draw.box([0, 0.39, 0.427], [0.51, 0.23, 0.145], glass);
    draw.line([[-0.225, 0.22, grilleZ], [0.225, 0.22, grilleZ]], "#66838e", 0.9);
  }
}

function ceilingRing(y: number, radius: number): Point3[] {
  const sides = 16;
  return Array.from({ length: sides }, (_, side) => {
    const angle = side * 2 * Math.PI / sides;
    return [radius * Math.cos(angle), y, radius * Math.sin(angle)];
  });
}

function roundCase(draw: Drawing, below: Point3[], above: Point3[]): void {
  draw.polygon(below, "#aabec9");
  below.forEach((point, index) => {
    const next = (index + 1) % below.length;
    const color = point[2] > 0 ? "#d8e2e6" : "#bbcbd3";
    draw.polygon([point, below[next], above[next], above[index]], color);
  });
  draw.polygon(above, "#edf4f6", "#8fa8b6");
}

function smokeDetector(draw: Drawing): void {
  const face = ceilingRing(0, 0.32);
  const sides = ceilingRing(0.72, 0.45);
  roundCase(draw, face, sides);
  roundCase(draw, ceilingRing(0.73, 0.49), ceilingRing(1, 0.49));
  const slots = ceilingRing(0.54, 0.43);
  const slotsAbove = ceilingRing(0.67, 0.45);
  slots.forEach((point, index) => draw.line([point, slotsAbove[index]], "#526e7d", 1));
}

function fireAlarmPanel(draw: Drawing): void {
  draw.box([0, 0, 0], [1, 1, 0.85], alarmRed);
  draw.box([0, 0.12, 0.435], [0.84, 0.77, 0.10], lightSteel);
  draw.box([0, 0.58, 0.483], [0.62, 0.19, 0.03], darkSteel);
  draw.line([[-0.24, 0.5, 0.49], [0.23, 0.5, 0.49]], "#526e7d", 1);
  for (const x of [-0.16, 0, 0.16]) {
    draw.box([x, 0.27, 0.486], [0.09, 0.09, 0.02], steel);
  }
}

function fireCallPoint(draw: Drawing): void {
  draw.box([0, 0, 0], [1, 1, 0.85], alarmRed);
  draw.box([0, 0.27, 0.434], [0.72, 0.48, 0.105], lightSteel);
  draw.box([0, 0.38, 0.493], [0.37, 0.22, 0.012], alarmRed);
}

function humiditySensor(draw: Drawing): void {
  draw.box([0, 0, 0], [1, 1, 0.86], lightSteel);
  draw.box([0, 0.12, 0.43], [0.84, 0.76, 0.09], blue);
  draw.polygon([[0, 0.79, 0.485], [0.21, 0.5, 0.485], [0.22, 0.36, 0.485],
    [0.12, 0.23, 0.485], [-0.12, 0.23, 0.485], [-0.22, 0.36, 0.485],
    [-0.21, 0.5, 0.485]], "#d9eef5", "#627e8e");
}

function lightSensor(draw: Drawing, onCeiling: boolean): void {
  roundCase(draw, ceilingRing(0.03, 0.44), ceilingRing(0.97, 0.44));
  const lens = ceilingRing(onCeiling ? 0 : 1, 0.22);
  draw.polygon(lens, "#5a7885", "#e9eedd");
}

function ceilingLight(draw: Drawing): void {
  draw.box([0, 0.21, 0], [1, 0.56, 1], lightSteel);
  draw.box([0, 0, 0], [0.92, 0.23, 0.83], ["#f3eed9", "#c8c3ae", "#e5dfc6"]);
  for (const x of [-0.35, 0.35]) {
    draw.box([x, 0.77, 0], [0.07, 0.23, 0.29], steel);
  }
}

function powerPanel(draw: Drawing): void {
  draw.box([0, 0, 0], [1, 1, 0.83], darkSteel);
  draw.box([0, 0.061, 0.407], [0.87, 0.878, 0.16], steel);
  draw.box([0.32, 0.438, 0.494], [0.042, 0.13, 0.011], darkSteel);
  draw.polygon([[-0.04, 0.73, 0.491], [0.095, 0.73, 0.491], [0.016, 0.60, 0.491], [0.11, 0.60, 0.491],
    [-0.075, 0.42, 0.491], [-0.017, 0.554, 0.491], [-0.12, 0.554, 0.491]], "#e5c57f", "#866b48");
}

function elevator(draw: Drawing): void {
  draw.box([0, 0, 0], [1, 1, 0.98], darkSteel);
  for (const x of [-0.218, 0.218]) {
    draw.box([x, 0.012, 0.48], [0.428, 0.886, 0.037], steel);
  }
  draw.box([0, 0.921, 0.49], [0.21, 0.063, 0.018], glass);
}

function stairs(draw: Drawing): void {
  const steps = 10;
  const tread = 1 / steps;
  for (let step = steps - 1; step >= 0; step -= 1) {
    draw.box([0, 0, 0.5 - (step + 0.5) * tread], [1, (step + 1) * tread, tread], steel);
  }
}

function backupPower(draw: Drawing): void {
  draw.box([0, 0, 0], [0.9, 0.08, 0.9], darkSteel);
  draw.box([0, 0.08, 0], [1, 0.91, 0.96], steel);
  draw.box([0, 0.64, 0.485], [0.72, 0.25, 0.03], darkSteel);
  draw.box([0, 0.69, 0.493], [0.49, 0.085, 0.014], glass);
  for (const y of [0.19, 0.28, 0.37, 0.46]) draw.box([0, y, 0.49], [0.66, 0.026, 0.02], darkSteel);
}

function securityCamera(draw: Drawing): void {
  draw.box([0, 0.87, -0.22], [0.52, 0.13, 0.46], lightSteel);
  draw.box([0, 0.51, -0.21], [0.14, 0.41, 0.13], steel);
  draw.box([0, 0.15, 0.04], [0.84, 0.50, 0.85], lightSteel);
  draw.box([0, 0.22, 0.463], [0.55, 0.35, 0.07], darkSteel);
  draw.polygon(circle(0.397, 0.499, 0.125), "#71a5be", "#203243");
}

function heatDetector(draw: Drawing): void {
  smokeDetector(draw);
  draw.polygon(circle(0.13, 0.433, 0.075), "#b56d42");
}

export function drawObject(draw: Drawing, item: SceneObject): void {
  if (item.shape.kind !== ShapeKind.Object) return;
  // The viewport places and turns the finished object using its map values.
  const shape = alongSize(draw, item.shape.size_m);
  switch (item.object_kind) {
    case "door": door(shape, false); break;
    case "emergency_exit": door(shape, true); break;
    case "desk": desk(shape); break;
    case "chair": chair(shape); break;
    case "cabinet": cabinet(shape); break;
    case "visitor_chair": visitorChair(shape); break;
    case "side_table": sideTable(shape); break;
    case "air_handler": airHandler(shape); break;
    case "air_outlet": airOutlet(shape); break;
    case "supply_fan": supplyFan(shape); break;
    case "backup_power": backupPower(shape); break;
    case "cooling_coil": coolingCoil(shape); break;
    case "temperature_sensor": sensor(shape, false); break;
    case "airflow_sensor": sensor(shape, true); break;
    case "smoke_detector": smokeDetector(shape); break;
    case "heat_detector": heatDetector(shape); break;
    case "security_camera": securityCamera(shape); break;
    case "fire_alarm_panel": fireAlarmPanel(shape); break;
    case "fire_call_point": fireCallPoint(shape); break;
    case "humidity_sensor": humiditySensor(shape); break;
    case "light_sensor": lightSensor(shape, item.shape.mount === SceneMount.Ceiling); break;
    case "ceiling_light": ceilingLight(shape); break;
    case "power_panel": powerPanel(shape); break;
    case "elevator": elevator(shape); break;
    case "stairs": stairs(shape); break;
    default: shape.box([0, 0, 0], [1, 1, 1], steel);
  }
}
