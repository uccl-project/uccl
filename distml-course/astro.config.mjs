import { defineConfig } from "astro/config";
import mdx from "@astrojs/mdx";
import sitemap from "@astrojs/sitemap";
import tailwind from "@astrojs/tailwind";
import pagefind from "astro-pagefind";
import rehypePrism from "rehype-prism-plus";
import rehypeSlug from "rehype-slug";
import rehypeAutolinkHeadings from "rehype-autolink-headings";

export default defineConfig({
  site: "https://uccl-project.github.io",
  base: "/distml",
  trailingSlash: "always",
  redirects: {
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
  integrations: [mdx(), sitemap(), tailwind(), pagefind()],
});
