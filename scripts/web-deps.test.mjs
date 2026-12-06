import test from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { builtForAnotherPlatform, nativeBindingPlatforms } from "./web-deps.mjs";

// A throwaway node_modules with the given package paths created inside it.
function fixture(packages) {
  const root = mkdtempSync(join(tmpdir(), "bgo-web-deps-"));
  for (const name of packages) {
    mkdirSync(join(root, ...name.split("/")), { recursive: true });
  }
  mkdirSync(join(root, "vite", "dist"), { recursive: true });
  return root;
}

function withFixture(packages, run) {
  const root = fixture(packages);
  try {
    return run(root);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

test("reads the platform from an installed optional binding", () => {
  withFixture(["@rollup/rollup-linux-x64-gnu"], (root) => {
    assert.deepEqual([...nativeBindingPlatforms(root)], ["linux-x64"]);
  });
});

test("reads a binding without a libc suffix", () => {
  withFixture(["@esbuild/linux-x64"], (root) => {
    assert.deepEqual([...nativeBindingPlatforms(root)], ["linux-x64"]);
  });
});

test("collects every platform the tree names", () => {
  withFixture(
    ["@rollup/rollup-win32-x64-msvc", "@rollup/rollup-darwin-arm64", "@esbuild/linux-arm64"],
    (root) => {
      assert.deepEqual([...nativeBindingPlatforms(root)].sort(), [
        "darwin-arm64",
        "linux-arm64",
        "win32-x64",
      ]);
    },
  );
});

test("a pure-JS tree names no platform", () => {
  withFixture([], (root) => {
    assert.equal(nativeBindingPlatforms(root).size, 0);
    assert.equal(builtForAnotherPlatform(root, "linux-x64").mismatch, false);
  });
});

test("a missing directory is not an error", () => {
  assert.equal(nativeBindingPlatforms(join(tmpdir(), "bgo-does-not-exist")).size, 0);
});

test("unscoped packages are ignored", () => {
  withFixture(["some-tool-linux-x64"], (root) => {
    assert.equal(nativeBindingPlatforms(root).size, 0);
  });
});

test("a tree built for another platform is a mismatch", () => {
  withFixture(["@rollup/rollup-linux-x64-gnu"], (root) => {
    const { platforms, mismatch } = builtForAnotherPlatform(root, "win32-x64");
    assert.equal(mismatch, true);
    assert.deepEqual([...platforms], ["linux-x64"]);
  });
});

test("a tree built for this platform is not a mismatch", () => {
  withFixture(["@rollup/rollup-linux-x64-gnu"], (root) => {
    assert.equal(builtForAnotherPlatform(root, "linux-x64").mismatch, false);
  });
});
