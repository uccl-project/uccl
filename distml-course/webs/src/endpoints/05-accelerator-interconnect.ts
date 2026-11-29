import { assetPaths, serveAsset } from "@utils/course-assets";

export const getStaticPaths = () => assetPaths("05-accelerator-interconnect");
export const GET = serveAsset;
