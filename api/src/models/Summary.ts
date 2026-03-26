/**
 * Mongoose model for persisting summarization results.
 *
 * Each document stores the original dialogue, the model-generated
 * extractive and abstractive summaries, and metadata (model name,
 * creation timestamp).
 */

import mongoose, { Document, Model, Schema } from "mongoose";

/**
 * TypeScript interface for a Summary document.
 */
export interface ISummary extends Document {
  /** The original customer support dialogue text. */
  dialogue: string;
  /** Key sentences extracted directly from the dialogue with citation numbers. */
  extractive_summary: string;
  /** Abstractive summary with inline citation references and semantic tags. */
  abstractive_summary: string;
  /** Timestamp of when the summarization was performed (auto-set). */
  createdAt: Date;
  /** Identifier of the model used (e.g., 'citeXtral', 'mixtralsumm'). */
  model_name: string;
}

const SummarySchema = new Schema<ISummary>(
  {
    dialogue: {
      type: String,
      required: true,
      trim: true,
      maxlength: 10_000,
    },
    extractive_summary: {
      type: String,
      required: true,
      trim: true,
    },
    abstractive_summary: {
      type: String,
      required: true,
      trim: true,
    },
    model_name: {
      type: String,
      required: true,
      default: "mixtralsumm",
      enum: ["mixtralsumm", "citeXtral"],
    },
  },
  {
    timestamps: true, // Adds createdAt and updatedAt automatically
    collection: "summaries",
  }
);

// Index for efficient history queries (newest first)
SummarySchema.index({ createdAt: -1 });

// Index for searching by model
SummarySchema.index({ model_name: 1 });

export const Summary: Model<ISummary> = mongoose.model<ISummary>(
  "Summary",
  SummarySchema
);
