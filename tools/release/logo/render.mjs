// Rend kirari.svg en kirari.png (256 px, Linux) et kirari.ico (16 à 256 px, Windows, images PNG dedans).
// Jusqu'à 32 px, l'icône vient de kirari-petit.svg, recadré sur les yeux : la carte entière n'y est plus qu'une tache.
// Demande rsvg-convert. Lancer node tools/release/logo/render.mjs.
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

// ICO : en-tête de 6 octets, une entrée de 16 octets par taille, puis les PNG à la suite.
const tete = Buffer.alloc(6 + 16 * tailles.length);
tete.writeUInt16LE(0, 0);
tete.writeUInt16LE(1, 2);
tete.writeUInt16LE(tailles.length, 4);
let decalage = tete.length;
tailles.forEach((t, i) => {
  const e = 6 + 16 * i;
  tete.writeUInt8(t >= 256 ? 0 : t, e);
  tete.writeUInt8(t >= 256 ? 0 : t, e + 1);
  tete.writeUInt16LE(1, e + 4);  // plans
  tete.writeUInt16LE(32, e + 6);  // bits par pixel
  tete.writeUInt32LE(images[i].length, e + 8);
  tete.writeUInt32LE(decalage, e + 12);
  decalage += images[i].length;
});
writeFileSync(join(release, "windows", "kirari.ico"), Buffer.concat([tete, ...images]));
