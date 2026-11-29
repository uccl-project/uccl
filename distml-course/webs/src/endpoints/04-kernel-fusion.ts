import { assetPaths, serveAsset } from "@utils/course-assets";

export const getStaticPaths = () => assetPaths("04-kernel-fusion");
export const GET = serveAsset;
