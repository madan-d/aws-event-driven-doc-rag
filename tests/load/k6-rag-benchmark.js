import http from "k6/http";
import { check, sleep } from "k6";
import { Trend, Rate } from "k6/metrics";

const retrievalMs = new Trend("rag_retrieval_ms", true);
const generationMs = new Trend("rag_generation_ms", true);
const citationHitRate = new Rate("rag_citation_hit_rate");

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const API_KEY = __ENV.API_KEY || "local-dev-key";

export const options = {
  stages: [
    { duration: "15s", target: 10 },  // Warm up connection pool & HNSW cache
    { duration: "45s", target: 35 },  // Steady enterprise concurrency
    { duration: "20s", target: 60 },  // Peak burst
    { duration: "10s", target: 0 },   // Ramp down
  ],
  thresholds: {
    http_req_failed: ["rate<0.01"],
    http_req_duration: ["p(95)<400", "p(99)<750"],
    rag_retrieval_ms: ["p(95)<120"],
    rag_citation_hit_rate: ["rate>0.95"],
  },
};

const QUERIES = [
  "What is our encryption standard for data at rest inside the VPC?",
  "How often are AWS Secrets Manager credentials rotated?",
  "What is the P1 incident response SLA for Tier-1 vendors?",
  "Which network endpoints prevent customer documents from leaving the AWS VPC?",
  "What happens when an S3 ingestion event fails processing?",
];

export function setup() {
  const healthRes = http.get(`${BASE_URL}/health`);
  check(healthRes, {
    "API health check is 200": (r) => r.status === 200,
  });

  const sampleDoc = [
    "Enterprise Zero-Egress Security Standard:",
    "All customer documents uploaded to S3 are encrypted with customer-managed KMS CMKs.",
    "Traffic between Lambda, ECS Fargate, S3, Secrets Manager, and Bedrock stays inside AWS PrivateLink VPC endpoints.",
    "Secrets Manager rotates API credentials every 30 days with zero-downtime grace keys.",
    "Failed S3 EventBridge ingestion events are routed to an encrypted SQS Dead-Letter Queue.",
    "Tier-1 vendors require a 15-minute P1 incident response SLA and 99.95% uptime.",
  ].join(" ");

  const formData = {
    file: http.file(sampleDoc, "k6-benchmark-policy.txt", "text/plain"),
  };
  const ingestRes = http.post(
    `${BASE_URL}/v1/documents/ingest?s3_key=raw/k6-benchmark-policy.txt`,
    formData,
    { headers: { "X-API-Key": API_KEY } }
  );
  check(ingestRes, {
    "Setup seed document ingested": (r) => r.status === 201 || r.status === 200,
  });
}

export default function () {
  const question = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const payload = JSON.stringify({
    question: question,
    top_k: 4,
    min_score: 0.05,
  });

  const params = {
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": API_KEY,
    },
  };

  const res = http.post(`${BASE_URL}/v1/query`, payload, params);
  const ok = check(res, {
    "query status 200": (r) => r.status === 200,
    "response has answer": (r) => Boolean(r.json("answer")),
  });

  if (ok) {
    const body = res.json();
    retrievalMs.add(body.retrieval_ms);
    generationMs.add(body.generation_ms);
    citationHitRate.add((body.citations || []).length > 0);
  }

  sleep(0.2);
}
