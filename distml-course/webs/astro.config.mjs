import { defineConfig } from "astro/config";
import { fileURLToPath } from "node:url";
import mdx from "@astrojs/mdx";
import sitemap from "@astrojs/sitemap";
import tailwind from "@astrojs/tailwind";
import pagefind from "astro-pagefind";
import rehypePrism from "rehype-prism-plus";
import rehypeSlug from "rehype-slug";
import rehypeAutolinkHeadings from "rehype-autolink-headings";

const courseSections = [
  "00-overview",
  "01-gpu-communication",
  "02-collective-communication",
  "03-ml-parallelism",
  "04-kernel-fusion",
  "05-accelerator-interconnect",
];

export default defineConfig({
  site: "https://uccl-project.github.io",
  base: "/distml",
  outDir: "../dist",
  trailingSlash: "always",
  // Cached HTML can outlive hashed CSS files replaced by a Pages deployment.
  // Keep course styles with their HTML so older pages remain readable.
  build: { inlineStylesheets: "always" },
  redirects: {
    "/gpu-communication/troubleshooting": "/distml/gpu-communication/congestion/#troubleshooting",
    "/kernel-fusion/compute-communication-overlap": "/distml/#kernel-fusion",
    "/kernel-fusion/kernel-fusion": "/distml/#kernel-fusion",
    "/kernel-fusion/e2e-example": "/distml/kernel-fusion/sm-scheduling/#e2e-example-impl--optimization",
    "/accelerator-interconnect/mita": "/distml/accelerator-interconnect/mtia-maia/",
    "/accelerator-interconnect/maia": "/distml/accelerator-interconnect/mtia-maia/",
  },
  prefetch: { prefetchAll: true, defaultStrategy: "viewport" },
  markdown: {
    rehypePlugins: [
      rehypeSlug,
      [rehypeAutolinkHeadings, {
        behavior: "wrap",
        properties: { className: ["heading-anchor"] },
      }],
      rehypePrism,
    ],
  },
  integrations: [
    mdx(), sitemap(), tailwind(), pagefind(),
    {
      name: "course-assets",
      hooks: {
        "astro:server:setup": ({ server }) => {
          // Chapters live outside the Vite project root and must be watched explicitly.
          server.watcher.add(courseSections.map((section) =>
            fileURLToPath(new URL(`../${section}/`, import.meta.url)),
          ));
        },
        "astro:config:setup": ({ injectRoute }) => {
          // Injected file endpoints use URLs without a trailing slash in dev too.
          for (const section of courseSections) {
            injectRoute({
              pattern: `/${section}/[...asset]`,
              entrypoint: `./src/endpoints/${section}.ts`,
            });
          }
        },
      },
    },
  ],
});
