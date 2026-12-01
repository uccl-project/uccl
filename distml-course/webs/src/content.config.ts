import { defineCollection, z } from "astro:content";
import { glob } from "astro/loaders";
import { COURSE_AUTHOR, COURSE_PARTS } from "./data/distml";

const distml = defineCollection({
  loader: glob({
    base: "..",
    pattern: [
      "00-overview/00-overview*.{md,mdx}",
      "0[1-5]-*/[0-9][0-9]-*.{md,mdx}",
    ],
  }),
  schema: z.union([
    z.object({
      type: z.literal("chapter").default("chapter"),
      slug: z.string(),
      title: z.string(),
      author: z.string().default(COURSE_AUTHOR),
      completed: z.string().regex(/^\d{4}-(0[1-9]|1[0-2])$/).optional(),
      description: z.string(),
      language: z.enum(["en", "zh"]).default("en"),
      part: z.number().int().min(1).max(COURSE_PARTS.length),
      order: z.number().int().positive(),
    }),
    z.object({
      type: z.literal("overview"),
      slug: z.string(),
      title: z.string(),
      description: z.string(),
      author: z.string().default(COURSE_AUTHOR),
      completed: z.string().regex(/^\d{4}-(0[1-9]|1[0-2])$/).optional(),
    }),
  ]),
});

export const collections = { distml };
