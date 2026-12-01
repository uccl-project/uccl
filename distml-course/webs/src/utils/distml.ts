import { getCollection, type CollectionEntry } from "astro:content";
import type { CourseLanguage } from "../data/i18n";

type ChapterEntry = CollectionEntry<"distml"> & {
  data: Extract<CollectionEntry<"distml">["data"], { type: "chapter" }>;
};

export type CourseChapter = ChapterEntry & {
  number: number;
  href: string;
};

export async function getCourseChapters(
  language: CourseLanguage = "en",
): Promise<CourseChapter[]> {
  const entries = await getCollection("distml");
  const allChapters = entries.filter(
    (entry): entry is ChapterEntry => entry.data.type === "chapter",
  );
  const englishChapters = allChapters.filter(
    (chapter) => chapter.data.language === "en",
  );
  const translatedByPosition = new Map(
    allChapters
      .filter((chapter) => chapter.data.language === "zh")
      .map((chapter) => [
        `${chapter.data.part}:${chapter.data.order}`,
        chapter,
      ]),
  );
  const chapters =
    language === "zh"
      ? englishChapters.map(
          (chapter) =>
            translatedByPosition.get(
              `${chapter.data.part}:${chapter.data.order}`,
            ) ?? chapter,
        )
      : englishChapters;
  chapters.sort(
    (a, b) => a.data.part - b.data.part || a.data.order - b.data.order,
  );

  const positions = new Set<string>();
  return chapters.map((chapter, index) => {
    const position = `${chapter.data.part}:${chapter.data.order}`;
    if (positions.has(position)) {
      throw new Error(
        `Duplicate DistML chapter position ${position}: ${chapter.id}`,
      );
    }
    positions.add(position);
    return {
      ...chapter,
      number: index + 1,
      href: `/distml/${chapter.data.slug}/`,
    };
  });
}
