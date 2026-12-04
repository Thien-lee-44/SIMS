export type MarkerAnchor = { id: string; x: number; y: number };
export type MarkerPosition = MarkerAnchor & { anchorX: number; anchorY: number };

export function separateMarkers(anchors: MarkerAnchor[], width: number, height: number, spacing: number): MarkerPosition[] {
  if (width <= 0 || height <= 0) return anchors.map((point) => ({ ...point, anchorX: point.x, anchorY: point.y }));
  const inset = spacing / 2;
  const step = spacing / 2;
  const cells = new Map<string, MarkerPosition[]>();
  const positions: MarkerPosition[] = [];
  function free(x: number, y: number): boolean {
    if (x < inset || x > width - inset || y < inset || y > height - inset) return false;
    const column = Math.floor(x / spacing), row = Math.floor(y / spacing);
    for (let dx = -1; dx <= 1; dx += 1) for (let dy = -1; dy <= 1; dy += 1) {
      if (cells.get(`${column + dx}:${row + dy}`)?.some((point) => Math.hypot(point.x - x, point.y - y) < spacing - 0.01)) return false;
    }
    return true;
  }
  // Entity order keeps selection and hover from moving neighbouring icons.
  for (const anchor of [...anchors].sort((a, b) => a.id.localeCompare(b.id))) {
    const x = Math.max(inset, Math.min(width - inset, anchor.x));
    const y = Math.max(inset, Math.min(height - inset, anchor.y));
    let found = free(x, y) ? { x, y } : undefined;
    const limit = Math.ceil(Math.max(width, height) / step);
    for (let ring = 1; !found && ring <= limit; ring += 1) {
      const offsets: { dx: number; dy: number }[] = [];
      for (let offset = -ring; offset <= ring; offset += 1) {
        offsets.push({ dx: offset, dy: -ring }, { dx: offset, dy: ring });
        if (Math.abs(offset) < ring) offsets.push({ dx: -ring, dy: offset }, { dx: ring, dy: offset });
      }
      offsets.sort((a, b) => a.dx * a.dx + a.dy * a.dy - b.dx * b.dx - b.dy * b.dy || a.dx - b.dx || a.dy - b.dy);
      found = offsets.map(({ dx, dy }) => ({ x: x + dx * step, y: y + dy * step })).find((point) => free(point.x, point.y));
    }
    if (!found) {
      // Dense views need a shared packing grid; independent offsets can strand free space.
      const slots: { x: number; y: number }[] = [];
      const rowHeight = spacing * Math.sqrt(3) / 2;
      for (let row = 0; inset + row * rowHeight <= height - inset; row += 1) {
        for (let column = 0; inset + (column + row % 2 / 2) * spacing <= width - inset; column += 1) {
          slots.push({ x: inset + (column + row % 2 / 2) * spacing, y: inset + row * rowHeight });
        }
      }
      if (slots.length >= anchors.length) return [...anchors].sort((a, b) => a.id.localeCompare(b.id)).map((point) => {
        let nearest = 0;
        for (let index = 1; index < slots.length; index += 1) {
          if ((slots[index].x - point.x) ** 2 + (slots[index].y - point.y) ** 2
            < (slots[nearest].x - point.x) ** 2 + (slots[nearest].y - point.y) ** 2) nearest = index;
        }
        const [slot] = slots.splice(nearest, 1);
        return { id: point.id, ...slot, anchorX: point.x, anchorY: point.y };
      });
    }
    const position = { id: anchor.id, ...(found ?? { x, y }), anchorX: anchor.x, anchorY: anchor.y };
    positions.push(position);
    const key = `${Math.floor(position.x / spacing)}:${Math.floor(position.y / spacing)}`;
    cells.set(key, [...(cells.get(key) ?? []), position]);
  }
  return positions;
}
