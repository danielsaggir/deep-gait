import { randomUUID } from "node:crypto";
import type { Request } from "express";
import multer from "multer";
import path from "node:path";
import { MAX_UPLOAD_MB } from "../config/env.js";

const ALLOWED = new Set([
  "video/mp4",
  "video/webm",
  "video/quicktime",
  "video/x-msvideo",
  "video/x-matroska",
  "application/octet-stream",
]);

type RequestWithTemp = Request & { tempDir?: string };

// Subject A and B can arrive with the same original name (e.g. both
// "video.mp4"); a timestamp alone can collide within the same millisecond
// and let one upload overwrite the other in the shared temp directory.
export function storedFilename(originalname: string): string {
  const safe = originalname.replace(/[^a-zA-Z0-9._-]/g, "_");
  return `${Date.now()}-${randomUUID().slice(0, 8)}-${safe}`;
}

export const uploadPair = multer({
  storage: multer.diskStorage({
    destination: (req, _file, cb) => {
      const dir = (req as RequestWithTemp).tempDir;
      if (!dir) {
        cb(new Error("missing temp directory"), "");
        return;
      }
      cb(null, dir);
    },
    filename: (_req, file, cb) => {
      cb(null, storedFilename(file.originalname));
    },
  }),
  limits: { fileSize: MAX_UPLOAD_MB * 1024 * 1024, files: 2 },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    const okExt = [".mp4", ".webm", ".mov", ".avi", ".mkv"].includes(ext);
    if (ALLOWED.has(file.mimetype) || okExt) {
      cb(null, true);
      return;
    }
    cb(new Error("UNSUPPORTED_VIDEO"));
  },
}).fields([
  { name: "videoA", maxCount: 1 },
  { name: "videoB", maxCount: 1 },
]);
