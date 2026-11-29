import { readFile, readdir } from "node:fs/promises";
import { extname, join, resolve } from "node:path";
import type { APIRoute } from "astro";
import legacyAssets from "../data/legacy-assets.json";

// Package scripts run from webs/. Only chapter images/ and code/ are published.
const courseRoot = resolve("..");
const contentTypes: Record<string, string> = {
  ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
  ".svg": "image/svg+xml", ".webp": "image/webp", ".gif": "image/gif",
  ".avif": "image/avif", ".pdf": "application/pdf",
  ".csv": "text/csv; charset=utf-8", ".json": "application/json",
};
const sourceExtensions = new Set([
  ".c", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py", ".md", ".txt",
  ".sh", ".yaml", ".yml",
]);

async function filesBelow(directory: string, prefix = ""): Promise<string[]> {
  const entries = await readdir(directory, { withFileTypes: true });
  const files: string[] = [];
  for (const entry of entries) {
    if (entry.name.startsWith(".") || entry.name === "__pycache__") continue;
    const relative = prefix + entry.name;
    if (entry.isDirectory()) {
      files.push(...await filesBelow(join(directory, entry.name), relative + "/"));
    } else if (entry.isFile()) {
      files.push(relative);
    }
  }
  return files;
}

export async function assetPaths(section: string) {
  const directory = join(courseRoot, section);
  const paths = new Map<string, string>();
  for (const relative of await filesBelow(directory)) {
    if (!/(^|\/)(images|code)\//.test(relative)) continue;
    const extension = extname(relative).toLowerCase();
    if (!(extension in contentTypes) && !sourceExtensions.has(extension)) continue;
    const file = join(directory, relative);
    paths.set(relative, file);
  }
  // Preserve published URLs while storing every asset only once in the sources.
  for (const [oldPath, newPath] of Object.entries(legacyAssets)) {
    if (!oldPath.startsWith(section + "/")) continue;
    const relative = newPath.slice(section.length + 1);
    const file = paths.get(relative);
    if (!file) throw new Error(`Missing legacy asset target: ${newPath}`);
    paths.set(oldPath.slice(section.length + 1), file);
  }
  return [...paths].map(([asset, file]) => ({ params: { asset }, props: { file } }));
}

export const serveAsset: APIRoute = async ({ props }) => {
  const file: string = props.file;
  return new Response(new Uint8Array(await readFile(file)), {
    headers: {
      "Content-Type": contentTypes[extname(file).toLowerCase()] ?? "text/plain; charset=utf-8",
    },
  });
};
