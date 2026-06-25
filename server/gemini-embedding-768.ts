import { Embeddings, EmbeddingsParams } from "@langchain/core/embeddings"

type TaskType = "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY"

type GeminiEmbeddingResponse = {
  embedding?: {
    values?: number[]
  }
  error?: {
    message?: string
  }
}

export class GeminiEmbedding768 extends Embeddings {
  private readonly apiKey: string
  private readonly model = "gemini-embedding-001"
  private readonly outputDimensionality = 768

  constructor(fields: EmbeddingsParams & { apiKey?: string } = {}) {
    super(fields)

    const apiKey = fields.apiKey ?? process.env.GOOGLE_API_KEY
    if (!apiKey) {
      throw new Error("GOOGLE_API_KEY is required for Gemini embeddings")
    }

    this.apiKey = apiKey
  }

  async embedDocuments(documents: string[]): Promise<number[][]> {
    return Promise.all(
      documents.map((document) => this.embed(document, "RETRIEVAL_DOCUMENT"))
    )
  }

  async embedQuery(document: string): Promise<number[]> {
    return this.embed(document, "RETRIEVAL_QUERY")
  }

  private async embed(text: string, taskType: TaskType): Promise<number[]> {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${this.model}:embedContent?key=${this.apiKey}`
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        content: {
          role: "user",
          parts: [{ text }],
        },
        taskType,
        outputDimensionality: this.outputDimensionality,
      }),
    })

    const body = (await response.json()) as GeminiEmbeddingResponse

    if (!response.ok) {
      throw new Error(
        body.error?.message ?? `Gemini embedding request failed with ${response.status}`
      )
    }

    const embedding = body.embedding?.values ?? []

    if (embedding.length !== this.outputDimensionality) {
      throw new Error(
        `Expected ${this.outputDimensionality} embedding dimensions, got ${embedding.length}`
      )
    }

    return embedding
  }
}
