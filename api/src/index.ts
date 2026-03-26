/**
 * Express application entry point.
 *
 * Sets up middleware (CORS, JSON parsing, logging, rate limiting),
 * mounts API routes, connects to MongoDB via Mongoose, and starts
 * the HTTP server on the configured port.
 */

import dotenv from "dotenv";
dotenv.config();

import express, { Application, Request, Response, NextFunction } from "express";
import cors from "cors";
import mongoose from "mongoose";
import morgan from "morgan";
import helmet from "helmet";
import rateLimit from "express-rate-limit";

import { summarizeRouter } from "./routes/summarize";

const app: Application = express();
const PORT = parseInt(process.env.PORT || "3000", 10);
const MONGO_URI = process.env.MONGO_URI || "mongodb://localhost:27017/factsumm";

// --- Security middleware ---
app.use(helmet());

// --- CORS ---
app.use(
  cors({
    origin: process.env.FRONTEND_URL || "*",
    methods: ["GET", "POST", "OPTIONS"],
    allowedHeaders: ["Content-Type", "Authorization"],
  })
);

// --- Body parsing ---
app.use(express.json({ limit: "1mb" }));
app.use(express.urlencoded({ extended: true }));

// --- Request logging ---
app.use(morgan("combined"));

// --- Rate limiting (100 requests per 15 minutes per IP) ---
const limiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  max: 100,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: "Too many requests. Please try again later." },
});
app.use("/api", limiter);

// --- Routes ---
app.use("/api", summarizeRouter);

// --- Health check ---
app.get("/health", (_req: Request, res: Response) => {
  res.json({
    status: "ok",
    service: "factual-summarization-api",
    timestamp: new Date().toISOString(),
    mongodb: mongoose.connection.readyState === 1 ? "connected" : "disconnected",
  });
});

// --- 404 handler ---
app.use((_req: Request, res: Response) => {
  res.status(404).json({ error: "Route not found" });
});

// --- Global error handler ---
app.use((err: Error, _req: Request, res: Response, _next: NextFunction) => {
  console.error("Unhandled error:", err);
  res.status(500).json({ error: "Internal server error", message: err.message });
});

// --- MongoDB connection ---
async function connectToMongoDB(): Promise<void> {
  try {
    await mongoose.connect(MONGO_URI);
    console.log(`Connected to MongoDB at ${MONGO_URI}`);
  } catch (err) {
    console.error("MongoDB connection failed:", err);
    process.exit(1);
  }
}

// --- Start server ---
async function start(): Promise<void> {
  await connectToMongoDB();
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Factual Summarization API running on port ${PORT}`);
    console.log(`ML service URL: ${process.env.ML_SERVICE_URL || "http://localhost:8000"}`);
  });
}

start().catch((err) => {
  console.error("Fatal startup error:", err);
  process.exit(1);
});

export default app;
