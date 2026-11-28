# Writing the DistML Course

All course source lives in `uccl/distml-course/`: chapters, Astro pages,
components, TypeScript, CSS, figures, datasets, and example code. This directory
is a standalone Astro project; paths below are relative to it.

Develop at `http://127.0.0.1:4322/distml/`. The published course remains at
<https://uccl-project.github.io/distml/>. Astro's `/distml` base keeps existing
chapter and asset URLs stable. The website repository builds and publishes the
course from `uccl/main` alongside the blog.

The overview page contains the overview and full chapter directory, inspired
by https://book.mlc.ai/. Every chapter uses the same persistent, independently
scrollable left directory, with the current chapter highlighted. On narrow
screens the directory is available from the “Course contents” disclosure above
the text.

## Files

```text
src/content/distml/
  00-overview.md              # Starting page content at /distml/
  01-gpu-communication/       # Chapters 01–06
  02-collective-communication/ # Chapters 07–11
  03-ml-parallelism/          # Chapters 12–16
  04-kernel-fusion/           # Chapters 17–21
  05-accelerator-interconnect/ # Chapters 22–24
src/data/distml.ts       # Course title, part titles, and descriptions
src/content/config.ts   # Chapter frontmatter schema
src/pages/              # Overview and generated chapter routes
src/layouts/CourseLayout.astro
src/components/CourseContents.astro
src/components/CoursePageContents.astro
src/styles/distml.css
public/                 # Figures and other course assets
```

The course has its own content collection. Chapters do not become blog posts or
appear in the blog's RSS feed, tag lists, or categories. The standalone course
search is available at `/distml/search/`.
The combined website also includes chapters in its global `/search/` index.

Edit the starting page content in `src/content/distml/00-overview.md`. Keep its
`type: overview` and `slug: overview` frontmatter and write ordinary Markdown below it, using `##`
for section headings. The overview's `title`, `description`, and `author` fields
control its heading, description, and byline. Its frontmatter is

```yaml
---
slug: overview
title: "Distributed ML Systems"
author: "Yang Zhou and the UCCL community"
description: ""
type: overview
---
```

The content appears
at `/distml/` above the chapter directory. The overview is excluded from chapter
numbering and previous/next navigation; the directory is generated from the
chapter files.

## Write a chapter

Edit the corresponding Markdown file in `src/content/distml/`. Write the chapter below its frontmatter; rename or remove headings as needed.
Use this frontmatter:

```yaml
---
title: "Data Parallelism"
author: "Yang Zhou and the UCCL community"
description: "Replicate training work and shard model state across GPUs."
slug: ml-parallelism/data-parallelism
part: 3
order: 1
---
```

- `slug`: the stable URL path below `/distml/`, without numeric prefixes,
  a leading slash, or a trailing slash. Keep it unchanged when renaming files.
- `part`: 1 for GPU communication, 2 for collective communication,
  3 for ML parallelism, 4 for kernel fusion,
  or 5 for accelerator interconnect.
- `order`: a positive integer giving the chapter's position within its part.
  Each position within a part must be unique; gaps are allowed.
- `author` sets the byline beneath the title. Edit the field in each chapter's
  frontmatter or in `00-overview.md` to credit that page's authors.

The layout supplies the chapter title as its H1. Start the body with `##`
headings; these automatically populate the chapter's “On this page” links.
Use `###` for subsections. Fenced code blocks, tables, links, images, and Markdown
footnotes use the course's Markdown support. MDX chapters are also
supported by the MDX integration.

## Add or reorder chapters

Add a `.md` file to the appropriate numbered part directory with the frontmatter above.
The overview, sidebar, chapter numbers, and previous/next links update
automatically. To reorder chapters, change `part` and `order`; chapter numbers
are assigned across the whole course.

Part folders use `01-` through `05-` prefixes. Chapter filenames use global
`01-` through `24-` prefixes, continuing across parts rather than restarting
within each part. Keep these prefixes in sync when adding or reordering
chapters. The `part` and `order` fields control the reading order.

Every chapter sets an explicit `slug`, so folder and filename numbers do not
appear in URLs. For example:

```text
src/content/distml/02-collective-communication/09-nccl.md
→ /distml/collective-communication/nccl/
```

Its frontmatter contains:

```yaml
slug: collective-communication/nccl
```

Retain this slug when renaming or moving the file to preserve its URL.
`00-overview.md` renders at `/distml/` and is excluded from chapter numbering.

## Figures, code, and references

Under `public/`, mirror the chapter's path under `src/content/distml/`, using the Markdown filename without `.md` as the asset directory. Overview figures go in `public/00-overview/`. For example:

```text
public/02-collective-communication/09-nccl/ring-allreduce.svg
```

Reference them using an absolute site path and descriptive alt text:

```markdown
![A four-rank ring allreduce schedule](/distml/02-collective-communication/09-nccl/ring-allreduce.svg)
```

Link between chapters with their full site paths, such as
`[NCCL](/distml/collective-communication/nccl/)`. Link a project, GPU model,
or source file directly from its name. For a claim drawn from a paper, blog
post, or guide, place a Markdown footnote beside the claim. Reuse the same
footnote when citing the source again. End the text with `## References` and
give each source's authors or organization, title, publication details when
available, and full clickable URL.

```markdown
The [UCCL](https://github.com/uccl-project/uccl) project provides GPU communication libraries.
Each DGX H100 GPU connects to NVSwitch over NVLink [^1].

## References

[^1]: NVIDIA. *NVIDIA DGX H100/H200 User Guide*, “Introduction to NVIDIA DGX H100/H200 Systems.” <https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html>
```

Pin software revisions and record the hardware and configuration for examples
and experiments.

## Preview and validate

Use Node.js 22 and pnpm 10.11.0. From the UCCL repository root:

```sh
cd distml-course
pnpm install --frozen-lockfile
pnpm dev
```

Open `http://127.0.0.1:4322/distml/`. To check types, render all routes, and build
the search index:

```sh
pnpm build
pnpm preview
```

The production preview defaults to `http://127.0.0.1:4322/distml/`. Search needs
the generated Pagefind index, so validate it after a production build.

## Publish

Develop changes on a feature branch and open a pull request in `uccl`. The
repository-root `.github/workflows/distml-course.yml` checks types, builds all
pages, and uploads the static course artifact. Automatic builds run on pull
requests and pushes to `main` when `distml-course/**` or
`.github/workflows/distml-course.yml` changes. Other UCCL changes do not trigger
a course build. You can also run the workflow manually. It only requests
deployment after a successful build on `main`; PRs cannot use the deployment
token.

The `notify-website` job sends `repository_dispatch` with event type
`distml-updated` to `uccl-project/uccl-project.github.io`. That repository's
deployment workflow always checks out the latest `main` from both repositories,
builds them, copies this project's `dist/` into the website's `dist/distml/`,
combines sitemaps, rebuilds global search, and publishes once. A failed build
leaves the published site unchanged. No generated files need to be committed or
copied manually, and no new hosting service is required.

The workflow must live in the UCCL repository's root `.github/workflows/`
directory for GitHub to discover it; all course implementation stays here.

### Deployment secret

`DISTML_WEBSITE_DISPATCH_TOKEN` is an Actions repository secret in **uccl**.
Use a fine-grained personal access token with:

- Resource owner: `uccl-project`.
- Repository access: only `uccl-project.github.io`.
- Repository permissions: **Contents: Read and write** and required **Metadata: Read-only**.

The token authorizes triggering the website workflow; reading the public course
repository needs no cross-repository credential. The website retains its own
existing `GH_PAT` publishing secret. Never put either token in source files.

The initial `distml-course-website-dispatch` token expires on **November 28, 2027**
(the organization's maximum 366-day lifetime). Before it expires, generate a
replacement with the same scope and update the UCCL Actions secret. If notification
fails, fix the secret and rerun the failed job, or manually run the website's
**Deploy Astro to GitHub Pages** workflow to publish the latest course.

### Initial rollout

Either repository's change can land first. If the website integration lands
first, it publishes the normal website while `distml-course/` is absent from
`uccl/main`. When this course directory and its workflow reach `uccl/main`, a
successful course build requests the first combined deployment. If the course
lands first, its dispatches have no listener until the website workflow reaches
`main`; merging that change then publishes the course. Local commits and draft
PRs do not publish.
