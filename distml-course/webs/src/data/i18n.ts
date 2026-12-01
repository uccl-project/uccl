import { COURSE_PARTS } from "./distml";

export type CourseLanguage = "en" | "zh";

interface CoursePartCopy {
  readonly number: number;
  readonly id: string;
  readonly title: string;
  readonly description: string;
}

interface CourseCopy {
  readonly htmlLang: string;
  readonly overviewSlug: string;
  readonly courseBrand: string;
  readonly repository: string;
  readonly search: string;
  readonly skipToContent: string;
  readonly tableOfContents: string;
  readonly courseContents: string;
  readonly onThisPage: string;
  readonly overview: string;
  readonly part: string;
  readonly chapter: string;
  readonly startLearning: string;
  readonly previous: string;
  readonly next: string;
  readonly courseOverview: string;
  readonly backToContents: string;
  readonly chapterNavigation: string;
  readonly parts: string;
  readonly chapters: string;
  readonly languagePicker: string;
  readonly partsData: readonly CoursePartCopy[];
}

const zhParts = [
  {
    title: "GPU 通信",
    description:
      "NVLink、RDMA、IBGDA，以及大规模 RDMA 网络的拓扑、拥塞控制与可观测性。",
  },
  {
    title: "集合通信",
    description: "集合通信原语与算法、NCCL、DeepEP，以及容错机制。",
  },
  {
    title: "机器学习并行",
    description: "数据并行、张量并行、专家并行、上下文并行和流水线并行。",
  },
  {
    title: "内核融合",
    description:
      "双批次重叠、Tile 级重叠、信号机制、缓冲区管理和 SM 调度。",
  },
  {
    title: "加速器互连",
    description: "TPU、Trainium、MTIA 和 MAIA 的互连技术。",
  },
] as const;

export const COURSE_I18N = {
  en: {
    htmlLang: "en",
    overviewSlug: "overview",
    courseBrand: "DistML Course",
    repository: "Course Repository",
    search: "Search",
    skipToContent: "Skip to content",
    tableOfContents: "Table of Contents",
    courseContents: "Course contents",
    onThisPage: "On this page",
    overview: "Overview",
    part: "Part",
    chapter: "Chapter",
    startLearning: "Start learning",
    previous: "Previous",
    next: "Next",
    courseOverview: "Course overview",
    backToContents: "Back to contents",
    chapterNavigation: "Chapter navigation",
    parts: "parts",
    chapters: "chapters",
    languagePicker: "Choose language",
    partsData: COURSE_PARTS,
  },
  zh: {
    htmlLang: "zh-CN",
    overviewSlug: "overview-zh",
    courseBrand: "DistML 课程",
    repository: "课程代码库",
    search: "搜索",
    skipToContent: "跳到正文",
    tableOfContents: "目录",
    courseContents: "课程目录",
    onThisPage: "本页内容",
    overview: "概览",
    part: "第",
    chapter: "第",
    startLearning: "开始学习",
    previous: "上一章",
    next: "下一章",
    courseOverview: "课程概览",
    backToContents: "返回课程目录",
    chapterNavigation: "章节导航",
    parts: "个部分",
    chapters: "章",
    languagePicker: "选择语言",
    partsData: COURSE_PARTS.map((part, index) => ({
      ...part,
      ...zhParts[index],
    })),
  },
} as const satisfies Record<CourseLanguage, CourseCopy>;

export function courseCopy(language: CourseLanguage): CourseCopy {
  return COURSE_I18N[language];
}
