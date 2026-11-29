import { assetPaths, serveAsset } from "@utils/course-assets";

export const getStaticPaths = () => assetPaths("02-collective-communication");
export const GET = serveAsset;
