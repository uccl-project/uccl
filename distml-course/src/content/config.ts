import { defineCollection, z } from "astro:content";
import { COURSE_AUTHOR, COURSE_PARTS } from "../data/distml";

const distml = defineCollection({
  type: "content",
  schema: z.union([
    z.object({
      type: z.literal("chapter").default("chapter"),
      title: z.string(),
      author: z.string().default(COURSE_AUTHOR),
      description: z.string(),
      part: z.number().int().min(1).max(COURSE_PARTS.length),
      order: z.number().int().positive(),
    }),
    z.object({
      type: z.literal("overview"),
      title: z.string(),
      description: z.string(),
      author: z.string().default(COURSE_AUTHOR),
    }),
  ]),
});

export const collections = { distml };
