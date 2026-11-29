import { assetPaths, serveAsset } from "@utils/course-assets";

export const getStaticPaths = () => assetPaths("01-gpu-communication");
export const GET = serveAsset;
