import { assetPaths, serveAsset } from "@utils/course-assets";

export const getStaticPaths = () => assetPaths("00-overview");
export const GET = serveAsset;
