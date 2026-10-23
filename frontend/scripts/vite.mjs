import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const viteBin = resolve(root, "node_modules/vite/bin/vite.js");
const result = spawnSync(process.execPath, [viteBin, ...process.argv.slice(2)], {
  cwd: root,
  stdio: "inherit",
  shell: false
});

process.exit(result.status ?? 1);

