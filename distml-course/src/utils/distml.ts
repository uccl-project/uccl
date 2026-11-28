import { getCollection, type CollectionEntry } from "astro:content";

type ChapterEntry = CollectionEntry<"distml"> & {
  data: Extract<CollectionEntry<"distml">["data"], { type: "chapter" }>;
};

export type CourseChapter = ChapterEntry & {
  number: number;
  href: string;
};

export async function getCourseChapters(): Promise<CourseChapter[]> {
  const entries = await getCollection("distml");
  const chapters = entries.filter(
    (entry): entry is ChapterEntry => entry.data.type === "chapter",
  );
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
      href: `/distml/${chapter.slug}/`,
    };
  });
}
