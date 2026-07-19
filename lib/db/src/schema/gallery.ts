// Gallery items schema
// Note: the actual table is created by the Python Flask server (app.py)
// at startup. This Drizzle definition exists for TypeScript type-checking
// and potential future use in Node.js tooling.

import { pgTable, serial, text, jsonb, integer, timestamp } from "drizzle-orm/pg-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod/v4";

export const galleryItemsTable = pgTable("gallery_items", {
  id: serial("id").primaryKey(),
  filename: text("filename").notNull(),
  resultImage: text("result_image").notNull(),
  originalImage: text("original_image"),
  settings: jsonb("settings"),
  width: integer("width").notNull().default(0),
  height: integer("height").notNull().default(0),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
});

export const insertGalleryItemSchema = createInsertSchema(galleryItemsTable).omit({ id: true, createdAt: true });
export type InsertGalleryItem = z.infer<typeof insertGalleryItemSchema>;
export type GalleryItem = typeof galleryItemsTable.$inferSelect;
