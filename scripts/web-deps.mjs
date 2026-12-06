// npm installs only the optional native binding for the platform it runs on.
// A node_modules built elsewhere — a Windows host mounted into a Linux
// container, say — looks installed but its binding will not load, which is how
// Vite fails with "Cannot find module '@rolldown/binding-linux-x64-gnu'".
//
//   node_modules/@rollup/rollup-linux-x64-gnu   -> "linux-x64"
//   node_modules/@esbuild/win32-x64             -> "win32-x64"
import { readdirSync } from "node:fs";
import { join } from "node:path";

// rollup prefixes the package (rollup-linux-x64-gnu); esbuild does not (linux-x64).
const BINDING = /(?:^|-)(linux|darwin|win32)-(x64|arm64|arm|ia32)(?:-(gnu|musl|msvc))?$/;

// The platforms named by the optional binding packages installed under `directory`.
export function nativeBindingPlatforms(directory) {
  const platforms = new Set();
  let scopes;
  try {
    scopes = readdirSync(directory);
  } catch {
    return platforms;
  }
  for (const scope of scopes) {
    if (!scope.startsWith("@")) continue;
    let packages;
    try {
      packages = readdirSync(join(directory, scope));
    } catch {
      continue;
    }
    for (const name of packages) {
      const match = BINDING.exec(name);
      if (match) platforms.add(`${match[1]}-${match[2]}`);
    }
  }
  return platforms;
}

// True when the tree names a platform and none of them is this one.
export function builtForAnotherPlatform(
  directory,
  platform = `${process.platform}-${process.arch}`,
) {
  const platforms = nativeBindingPlatforms(directory);
  return { platforms, mismatch: platforms.size > 0 && !platforms.has(platform) };
}
