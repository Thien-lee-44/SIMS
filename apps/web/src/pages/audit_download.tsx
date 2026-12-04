/** Original audit content is downloaded, not rendered as operator instructions. */
export function AuditDownload({ value, name = "analysis-audit.json", children = "Download original audit" }: {
  value: unknown; name?: string; children?: string;
}) {
  if (value == null || value === "") return null;
  const download = () => {
    const content = typeof value === "string" ? value : JSON.stringify(value, null, 2);
    const url = URL.createObjectURL(new Blob([content], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url; link.download = name; link.hidden = true;
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return <button type="button" onClick={download}>{children}</button>;
}
