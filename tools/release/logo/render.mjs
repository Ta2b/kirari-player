// Renders kirari.svg into kirari.png (256 px, Linux) and kirari.ico (16 to 256 px, Windows, PNG images
// inside). Up to 32 px, the icon comes from kirari-petit.svg (tighter framing and stronger contrast). Needs
// rsvg-convert. Run node tools/release/logo/render.mjs.
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ici = dirname(fileURLToPath(import.meta.url));
const release = dirname(ici);
const tailles = [16, 24, 32, 48, 64, 128, 256];
const svg = join(ici, "kirari.svg");
const petit = join(ici, "kirari-petit.svg");
const images = tailles.map((t) =>
  execFileSync("rsvg-convert", ["--width", String(t), "--height", String(t), t <= 32 ? petit : svg], {
    stdio: ["ignore", "pipe", "inherit"],
  }));

writeFileSync(join(release, "linux", "kirari.png"), images.at(-1));

// ICO: 6-byte header, one 16-byte entry per size, then the PNGs one after the other.
const tete = Buffer.alloc(6 + 16 * tailles.length);
tete.writeUInt16LE(0, 0);
tete.writeUInt16LE(1, 2);
tete.writeUInt16LE(tailles.length, 4);
let decalage = tete.length;
tailles.forEach((t, i) => {
  const e = 6 + 16 * i;
  tete.writeUInt8(t >= 256 ? 0 : t, e);
  tete.writeUInt8(t >= 256 ? 0 : t, e + 1);
  tete.writeUInt16LE(1, e + 4);  // planes
  tete.writeUInt16LE(32, e + 6);  // bits per pixel
  tete.writeUInt32LE(images[i].length, e + 8);
  tete.writeUInt32LE(decalage, e + 12);
  decalage += images[i].length;
});
writeFileSync(join(release, "windows", "kirari.ico"), Buffer.concat([tete, ...images]));
