# Writing the DistML Course

All course source lives in `uccl/distml-course/`: chapters, Astro pages,
components, TypeScript, CSS, figures, datasets, and benchmark code. The website
implementation lives in `webs/`; paths below are relative to `distml-course/`.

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
distml-course/
  README.md                         # Course development and publishing guide
  pnpm-lock.yaml                    # Locked web dependencies
  00-overview/
    00-overview.md                   # Starting page at /distml/
    images/
  01-gpu-communication/
    01-nvlink.md
    02-rdma.md
    03-ibgda.md
    04-topology.md
    05-congestion.md
    images/                         # Shared figures, prefixed by chapter number
      01-topologies.png
      02-bandwidth.png
      03-bandwidth.png
    code/                           # Benchmarks, displayed results, and one plot script per chapter
      01-bench.cu
      02-bench.py
      03-plot.py
      ...
  02-collective-communication/       # Chapters 06–10
  03-ml-parallelism/                 # Chapters 11–15
  04-kernel-fusion/                  # Chapters 16–20
  05-accelerator-interconnect/       # Chapters 21–23
  webs/
    package.json                    # Web dependencies and commands
    .npmrc                          # Keeps pnpm-lock.yaml at the course root
    astro.config.mjs
    tailwind.config.mjs
    tsconfig.json
    public/logos/                   # Site-wide branding only
    src/content.config.ts           # Loads numbered chapter files from the root
    src/data/distml.ts              # Course and part titles/descriptions
    src/pages/                      # Overview, chapter, and search pages
    src/endpoints/                  # Downloadable figures, code, and data
    src/layouts/
    src/components/
    src/styles/
    src/utils/
  dist/                             # Generated site; ignored by Git
```

Chapter Markdown files sit directly in their numbered part folder. Each part
shares one `images/` folder and one `code/` folder. Asset filenames start with
the owning chapter number, such as `02-bandwidth.png` or `03-fifo.csv`. CSV
data used by the chapters lives with the benchmark code. Create asset folders only
when needed; empty folders are not required.
`dist/`, `node_modules/`, and Astro caches are generated and ignored by Git.

The course has its own content collection. Chapters do not become blog posts or
appear in the blog's RSS feed, tag lists, or categories. The standalone course
search is available at `/distml/search/`.
The combined website also includes chapters in its global `/search/` index.

Edit the starting page content in `00-overview/00-overview.md`. Keep its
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

Edit the Markdown file in its numbered part folder, such as
`01-gpu-communication/02-rdma.md`. Write below its frontmatter;
rename or remove headings as needed.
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
- `completed` optionally records the finish month as `"YYYY-MM"` for a chapter
  or overview, for example `completed: "2026-11"`. It displays `Nov 2026` after
  the author byline. Omit this field until the page is finished.

The layout supplies the chapter title as its H1. Start the body with `##`
headings; these automatically populate the chapter's “On this page” links.
Use `###` for subsections. Fenced code blocks, tables, links, images, and Markdown
footnotes use the course's Markdown support. MDX chapters with the same naming
pattern are also supported.

## Add or reorder chapters

Add a numbered `.md` file directly to the appropriate part folder with the
frontmatter above.
The overview, sidebar, chapter numbers, and previous/next links update
automatically. To reorder chapters, change `part` and `order`; chapter numbers
are assigned across the whole course.

Part folders use `01-` through `05-` prefixes. Chapter filenames use global
`01-` through `23-` prefixes, continuing across parts rather than restarting
within each part. Keep these prefixes in sync when adding or reordering
chapters. The `part` and `order` fields control the reading order.

Every chapter sets an explicit `slug`, so folder and filename numbers do not
appear in URLs. For example:

```text
02-collective-communication/08-nccl.md
→ /distml/collective-communication/nccl/
```

Its frontmatter contains:

```yaml
slug: collective-communication/nccl
```

Retain this slug when renaming or moving the file to preserve its URL.
`00-overview/00-overview.md` renders at `/distml/` and is excluded from chapter numbering.

## Figures, code, and references

Put figures in the part's shared `images/` folder. Keep only formatted benchmark
code (including required helpers), results shown in the chapter, and one
`NN-plot.py` script per chapter in its shared `code/` folder. Keep intermediate
logs, unused measurements, and standalone experiment notes out of `code/`.
Prefix each filename with the owning chapter's two-digit number. Overview figures use `00-` and belong in
`00-overview/images/`. For example:

```text
02-collective-communication/
  08-nccl.md
  images/08-ring-allreduce.png
  code/08-benchmark.cu
```

The site publishes assets under `/distml/` followed by their path from the
course root. Use absolute site paths and descriptive alt text:

```markdown
![A four-rank ring allreduce schedule](/distml/02-collective-communication/images/08-ring-allreduce.png)
[Download the benchmark](/distml/02-collective-communication/code/08-benchmark.cu)
```

Images are served at their original resolution. Existing links to assets from
the old layout remain available through `webs/src/data/legacy-assets.json`;
new links should use the paths above. Only supported image, source, and data
file types inside `images/` and `code/` are published. Chapter Markdown renders
as pages. Run a chapter's `NN-plot.py` with Matplotlib installed to regenerate
its measured plots from the adjacent CSVs. Write PNGs to `../images/` with the
chapter's numeric prefix, as
`01-gpu-communication/code/03-plot.py` does.

Link between chapters with their full site paths, such as
`[NCCL](/distml/collective-communication/nccl/)`. Link a project, GPU model,
or source file directly from its name. For a claim drawn from a paper, blog
post, or guide, place a Markdown footnote immediately after the relevant word
or phrase, with a space before the marker, rather than appending it after a
period or at the end of the sentence. Reuse the same footnote when citing the
source again. End the text with `## References` and
give each source's authors or organization, title, publication details when
available, and full clickable URL.

```markdown
The [UCCL](https://github.com/uccl-project/uccl) project provides GPU communication libraries.
Each DGX H100 GPU [^1] connects to NVSwitch over NVLink.

## References

[^1]: NVIDIA. *NVIDIA DGX H100/H200 User Guide*, “Introduction to NVIDIA DGX H100/H200 Systems.” <https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html>
```

Pin software revisions and record the hardware and configuration for examples
and experiments.

## Preview and validate

Use Node.js 22 and pnpm 10.11.0. From the UCCL repository root:

```sh
cd distml-course
pnpm --dir webs install --frozen-lockfile
pnpm --dir webs dev
```

Open `http://127.0.0.1:4322/distml/`. To check types, render all routes, and build
the search index:

```sh
pnpm --dir webs build
pnpm --dir webs preview
```

The production preview defaults to `http://127.0.0.1:4322/distml/`. Search needs
the generated Pagefind index, so validate it after a production build.
The commands run the web package from `webs/`, use the root `pnpm-lock.yaml`,
and write the production site to `dist/`. Chapter edits reload during development.
Restart the dev server after adding or renaming asset files so its routes refresh.

## Publish

Develop changes on a feature branch and open a pull request in `uccl`. The
repository-root `.github/workflows/distml-course.yml` checks types, builds all
pages, and uploads the static course artifact. Automatic builds run on pull
requests and pushes to `main` when `distml-course/**` or
`.github/workflows/distml-course.yml` changes. Other UCCL changes do not trigger
a course build. Course-only changes also skip the UCCL code CI workflow and
both code-formatting jobs. A lightweight formatting-scope job still runs so
the required formatting checks can report a skipped result without blocking
merges. PRs that also change UCCL code or its CI configuration still run the
normal checks. You can also run the course workflow manually. It only requests
deployment after a successful build on `main`; PRs cannot use the deployment
token.

On pull requests, a second check named **Website integration** downloads that
PR's course build and combines it with `uccl-project.github.io/main`, using the
same assembly script as deployment. It builds the website, mounts the course
at `/distml/`, combines sitemaps, and rebuilds global search. The check reports
success or failure on the PR and saves the combined output as a
`distml-website-preview` artifact for seven days; it does not publish a preview
URL or change the live site. It uses only read access and needs no deployment
secret, including for fork PRs. The website integration in
[website PR #23](https://github.com/uccl-project/uccl-project.github.io/pull/23)
must be merged into the website's `main` branch before this check can pass.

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
