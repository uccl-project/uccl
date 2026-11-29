import { assetPaths, serveAsset } from "@utils/course-assets";

export const getStaticPaths = () => assetPaths("03-ml-parallelism");
export const GET = serveAsset;
