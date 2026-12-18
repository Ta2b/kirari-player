// Renders kirari.svg into kirari.png (256 px, Linux) and kirari.ico (16 to 256 px, Windows, PNG images
// inside). Up to 32 px, the icon comes from kirari-small.svg (tighter framing and stronger contrast). Needs
// rsvg-convert. Run node tools/release/logo/render.mjs.
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const release = dirname(here);
const sizes = [16, 24, 32, 48, 64, 128, 256];
const svg = join(here, "kirari.svg");
const small = join(here, "kirari-small.svg");
const images = sizes.map((t) =>
  execFileSync("rsvg-convert", ["--width", String(t), "--height", String(t), t <= 32 ? small : svg], {
    stdio: ["ignore", "pipe", "inherit"],
  }));

writeFileSync(join(release, "linux", "kirari.png"), images.at(-1));

// ICO: 6-byte header, one 16-byte entry per size, then the PNGs one after the other.
const header = Buffer.alloc(6 + 16 * sizes.length);
header.writeUInt16LE(0, 0);
header.writeUInt16LE(1, 2);
header.writeUInt16LE(sizes.length, 4);
let offset = header.length;
sizes.forEach((t, i) => {
  const e = 6 + 16 * i;
  header.writeUInt8(t >= 256 ? 0 : t, e);
  header.writeUInt8(t >= 256 ? 0 : t, e + 1);
  header.writeUInt16LE(1, e + 4);  // planes
  header.writeUInt16LE(32, e + 6);  // bits per pixel
  header.writeUInt32LE(images[i].length, e + 8);
  header.writeUInt32LE(offset, e + 12);
  offset += images[i].length;
});
writeFileSync(join(release, "windows", "kirari.ico"), Buffer.concat([header, ...images]));
