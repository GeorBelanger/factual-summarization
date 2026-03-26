/**
 * Express router for summarization endpoints.
 *
 * POST /api/summarize
 *   Accepts a dialogue string, calls the Python ML service, persists the
 *   result to MongoDB, and returns the structured summary.
 *
 * GET /api/history
 *   Returns the 50 most recent summarization records from MongoDB.
 */

import { Router, Request, Response } from "express";
import axios, { AxiosError } from "axios";
import { Summary, ISummary } from "../models/Summary";

export const summarizeRouter = Router();

const ML_SERVICE_URL =
  process.env.ML_SERVICE_URL || "http://localhost:8000";

interface SummarizeRequestBody {
  dialogue: string;
  max_new_tokens?: number;
}

interface MLServiceResponse {
  extractive_summary: string;
  abstractive_summary: string;
  model_name?: string;
}

/**
 * POST /api/summarize
 *
 * Accepts a customer support dialogue, forwards it to the Python ML service,
 * stores the result in MongoDB, and returns the summary.
 *
 * Request body:
 *   { "dialogue": string, "max_new_tokens"?: number }
 *
 * Response:
 *   { "id": string, "extractive_summary": string, "abstractive_summary": string,
 *     "model_name": string, "createdAt": string }
 */
summarizeRouter.post(
  "/summarize",
  async (req: Request<{}, {}, SummarizeRequestBody>, res: Response) => {
    const { dialogue, max_new_tokens = 450 } = req.body;

    if (!dialogue || typeof dialogue !== "string" || dialogue.trim().length === 0) {
      return res.status(400).json({
        error: "Invalid request: 'dialogue' field is required and must be a non-empty string.",
      });
    }

    if (dialogue.length > 10_000) {
      return res.status(400).json({
        error: "Dialogue too long. Maximum 10,000 characters.",
      });
    }

    // Forward request to the Python ML service
    let mlResponse: MLServiceResponse;
    try {
      const response = await axios.post<MLServiceResponse>(
        `${ML_SERVICE_URL}/summarize`,
        { dialogue: dialogue.trim(), max_new_tokens },
        { timeout: 120_000 } // 2-minute timeout for large model inference
      );
      mlResponse = response.data;
    } catch (err) {
      const axiosErr = err as AxiosError;
      const statusCode = axiosErr.response?.status || 503;
      const detail =
        (axiosErr.response?.data as { detail?: string })?.detail ||
        axiosErr.message;

      console.error(`ML service error (${statusCode}): ${detail}`);
      return res.status(statusCode).json({
        error: "ML service request failed.",
        detail,
      });
    }

    // Persist the result to MongoDB
    let savedRecord: ISummary;
    try {
      const summary = new Summary({
        dialogue: dialogue.trim(),
        extractive_summary: mlResponse.extractive_summary,
        abstractive_summary: mlResponse.abstractive_summary,
        model_name: mlResponse.model_name || "mixtralsumm",
      });
      savedRecord = await summary.save();
    } catch (dbErr) {
      console.error("MongoDB save error:", dbErr);
      // Return the ML result even if DB persistence fails
      return res.status(200).json({
        warning: "Summary generated but could not be persisted to database.",
        extractive_summary: mlResponse.extractive_summary,
        abstractive_summary: mlResponse.abstractive_summary,
        model_name: mlResponse.model_name,
      });
    }

    return res.status(201).json({
      id: savedRecord._id,
      extractive_summary: savedRecord.extractive_summary,
      abstractive_summary: savedRecord.abstractive_summary,
      model_name: savedRecord.model_name,
      createdAt: savedRecord.createdAt,
    });
  }
);

/**
 * GET /api/history
 *
 * Returns the 50 most recent summarization records, ordered by creation date
 * descending (newest first).
 *
 * Response:
 *   { "count": number, "results": ISummary[] }
 */
summarizeRouter.get("/history", async (_req: Request, res: Response) => {
  try {
    const records = await Summary.find()
      .sort({ createdAt: -1 })
      .limit(50)
      .select("-__v")
      .lean();

    return res.status(200).json({
      count: records.length,
      results: records,
    });
  } catch (err) {
    console.error("History fetch error:", err);
    return res.status(500).json({ error: "Failed to fetch summarization history." });
  }
});
