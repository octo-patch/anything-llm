/* eslint-env jest, node */
const { MiniMaxLLM } = require("../../../../utils/AiProviders/minimax");

// Mock external dependencies
jest.mock("openai", () => {
  return {
    OpenAI: jest.fn().mockImplementation(() => ({
      chat: {
        completions: {
          create: jest.fn(),
        },
      },
      models: {
        list: jest.fn().mockResolvedValue({
          data: [
            { id: "MiniMax-M2.7", owned_by: "minimax" },
            { id: "MiniMax-M2.7-highspeed", owned_by: "minimax" },
            { id: "MiniMax-M2.5", owned_by: "minimax" },
            { id: "MiniMax-M2.5-highspeed", owned_by: "minimax" },
          ],
        }),
      },
    })),
  };
});

jest.mock("../../../../utils/EmbeddingEngines/native", () => ({
  NativeEmbedder: jest.fn().mockImplementation(() => ({
    embedTextInput: jest.fn().mockResolvedValue([0.1, 0.2, 0.3]),
    embedChunks: jest.fn().mockResolvedValue([[0.1, 0.2, 0.3]]),
  })),
}));

jest.mock("../../../../utils/AiProviders/modelMap", () => ({
  MODEL_MAP: {
    get: jest.fn((provider, model) => {
      if (provider !== "minimax") return null;
      const map = {
        "MiniMax-M2.7": 1000000,
        "MiniMax-M2.7-highspeed": 1000000,
        "MiniMax-M2.5": 204000,
        "MiniMax-M2.5-highspeed": 204000,
      };
      return map[model] ?? null;
    }),
  },
}));

jest.mock("../../../../utils/helpers/chat/LLMPerformanceMonitor", () => ({
  LLMPerformanceMonitor: {
    measureAsyncFunction: jest.fn(async (promise) => {
      const output = await promise;
      return { output, duration: 0.5 };
    }),
    measureStream: jest.fn(async ({ func }) => {
      const stream = await func;
      return stream;
    }),
  },
}));

jest.mock("../../../../utils/helpers/chat/responses", () => ({
  writeResponseChunk: jest.fn(),
  clientAbortedHandler: jest.fn(),
}));

describe("MiniMaxLLM", () => {
  const originalEnv = process.env;

  beforeEach(() => {
    jest.clearAllMocks();
    process.env = {
      ...originalEnv,
      MINIMAX_API_KEY: "test-api-key",
      MINIMAX_MODEL_PREF: "MiniMax-M2.7",
    };
  });

  afterEach(() => {
    process.env = originalEnv;
  });

  describe("constructor", () => {
    test("should initialize with default values", () => {
      const llm = new MiniMaxLLM();
      expect(llm.className).toBe("MiniMaxLLM");
      expect(llm.model).toBe("MiniMax-M2.7");
      expect(llm.defaultTemp).toBe(0.7);
    });

    test("should throw error when API key is missing", () => {
      delete process.env.MINIMAX_API_KEY;
      expect(() => new MiniMaxLLM()).toThrow("No MiniMax API key was set.");
    });

    test("should use model preference from parameter", () => {
      const llm = new MiniMaxLLM(null, "MiniMax-M2.5");
      expect(llm.model).toBe("MiniMax-M2.5");
    });

    test("should use model preference from env when no parameter", () => {
      process.env.MINIMAX_MODEL_PREF = "MiniMax-M2.5-highspeed";
      const llm = new MiniMaxLLM();
      expect(llm.model).toBe("MiniMax-M2.5-highspeed");
    });

    test("should fall back to MiniMax-M2.7 when no preference set", () => {
      delete process.env.MINIMAX_MODEL_PREF;
      const llm = new MiniMaxLLM();
      expect(llm.model).toBe("MiniMax-M2.7");
    });

    test("should set correct context window limits", () => {
      const llm = new MiniMaxLLM();
      expect(llm.limits.history).toBe(1000000 * 0.15);
      expect(llm.limits.system).toBe(1000000 * 0.15);
      expect(llm.limits.user).toBe(1000000 * 0.7);
    });
  });

  describe("streamingEnabled", () => {
    test("should return true since streamGetChatCompletion exists", () => {
      const llm = new MiniMaxLLM();
      expect(llm.streamingEnabled()).toBe(true);
    });
  });

  describe("promptWindowLimit", () => {
    test("static method should return context window for known model", () => {
      expect(MiniMaxLLM.promptWindowLimit("MiniMax-M2.7")).toBe(1000000);
      expect(MiniMaxLLM.promptWindowLimit("MiniMax-M2.5")).toBe(204000);
    });

    test("instance method should return context window for current model", () => {
      const llm = new MiniMaxLLM();
      expect(llm.promptWindowLimit()).toBe(1000000);
    });

    test("should return fallback for unknown model", () => {
      const { MODEL_MAP } = require("../../../../utils/AiProviders/modelMap");
      MODEL_MAP.get.mockReturnValueOnce(null);
      const llm = new MiniMaxLLM(null, "unknown-model");
      expect(llm.promptWindowLimit()).toBe(1000000); // fallback
    });
  });

  describe("constructPrompt", () => {
    test("should construct prompt with system, history, and user messages", () => {
      const llm = new MiniMaxLLM();
      const result = llm.constructPrompt({
        systemPrompt: "You are helpful.",
        contextTexts: [],
        chatHistory: [{ role: "user", content: "hi" }],
        userPrompt: "Hello!",
      });

      expect(result).toHaveLength(3);
      expect(result[0].role).toBe("system");
      expect(result[0].content).toBe("You are helpful.");
      expect(result[1].role).toBe("user");
      expect(result[1].content).toBe("hi");
      expect(result[2].role).toBe("user");
      expect(result[2].content).toBe("Hello!");
    });

    test("should append context when provided", () => {
      const llm = new MiniMaxLLM();
      const result = llm.constructPrompt({
        systemPrompt: "Be helpful.",
        contextTexts: ["Context chunk 1", "Context chunk 2"],
        chatHistory: [],
        userPrompt: "Question?",
      });

      expect(result[0].content).toContain("[CONTEXT 0]");
      expect(result[0].content).toContain("Context chunk 1");
      expect(result[0].content).toContain("[CONTEXT 1]");
      expect(result[0].content).toContain("Context chunk 2");
    });
  });

  describe("isValidChatCompletionModel", () => {
    test("should return true for valid model", async () => {
      const llm = new MiniMaxLLM();
      const result = await llm.isValidChatCompletionModel("MiniMax-M2.7");
      expect(result).toBe(true);
    });

    test("should return false for invalid model", async () => {
      const llm = new MiniMaxLLM();
      const result = await llm.isValidChatCompletionModel("nonexistent-model");
      expect(result).toBe(false);
    });
  });

  describe("getChatCompletion", () => {
    test("should return text response and metrics", async () => {
      const llm = new MiniMaxLLM();
      llm.openai.chat.completions.create.mockResolvedValue({
        choices: [{ message: { content: "Hello from MiniMax!" } }],
        usage: {
          prompt_tokens: 10,
          completion_tokens: 5,
          total_tokens: 15,
        },
      });

      const result = await llm.getChatCompletion(
        [{ role: "user", content: "Hello" }],
        { temperature: 0.7 }
      );

      expect(result.textResponse).toBe("Hello from MiniMax!");
      expect(result.metrics.prompt_tokens).toBe(10);
      expect(result.metrics.completion_tokens).toBe(5);
      expect(result.metrics.total_tokens).toBe(15);
      expect(result.metrics.provider).toBe("MiniMaxLLM");
    });

    test("should throw error for invalid model", async () => {
      const llm = new MiniMaxLLM(null, "invalid-model");
      llm.openai.models.list.mockResolvedValue({ data: [] });

      await expect(
        llm.getChatCompletion([{ role: "user", content: "Hello" }], {
          temperature: 0.7,
        })
      ).rejects.toThrow("is not valid for chat completion");
    });

    test("should throw error on empty choices", async () => {
      const llm = new MiniMaxLLM();
      llm.openai.chat.completions.create.mockResolvedValue({
        choices: [],
      });

      await expect(
        llm.getChatCompletion([{ role: "user", content: "Hello" }], {
          temperature: 0.7,
        })
      ).rejects.toThrow("Invalid response body returned from MiniMax");
    });
  });

  describe("temperature clamping", () => {
    test("should clamp temperature of 0 to 0.01", async () => {
      const llm = new MiniMaxLLM();
      llm.openai.chat.completions.create.mockResolvedValue({
        choices: [{ message: { content: "response" } }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      });

      await llm.getChatCompletion([{ role: "user", content: "test" }], {
        temperature: 0,
      });

      expect(llm.openai.chat.completions.create).toHaveBeenCalledWith(
        expect.objectContaining({ temperature: 0.01 })
      );
    });

    test("should keep temperature of 0.7 unchanged", async () => {
      const llm = new MiniMaxLLM();
      llm.openai.chat.completions.create.mockResolvedValue({
        choices: [{ message: { content: "response" } }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      });

      await llm.getChatCompletion([{ role: "user", content: "test" }], {
        temperature: 0.7,
      });

      expect(llm.openai.chat.completions.create).toHaveBeenCalledWith(
        expect.objectContaining({ temperature: 0.7 })
      );
    });

    test("should clamp temperature above 1.0 to 1.0", async () => {
      const llm = new MiniMaxLLM();
      llm.openai.chat.completions.create.mockResolvedValue({
        choices: [{ message: { content: "response" } }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      });

      await llm.getChatCompletion([{ role: "user", content: "test" }], {
        temperature: 1.5,
      });

      expect(llm.openai.chat.completions.create).toHaveBeenCalledWith(
        expect.objectContaining({ temperature: 1.0 })
      );
    });
  });

  describe("streamGetChatCompletion", () => {
    test("should create stream request with correct params", async () => {
      const llm = new MiniMaxLLM();
      const mockStream = {
        [Symbol.asyncIterator]: async function* () {
          yield {
            choices: [{ delta: { content: "Hello" }, finish_reason: null }],
          };
        },
      };
      llm.openai.chat.completions.create.mockResolvedValue(mockStream);

      const result = await llm.streamGetChatCompletion(
        [{ role: "user", content: "Hello" }],
        { temperature: 0.5 }
      );

      expect(llm.openai.chat.completions.create).toHaveBeenCalledWith(
        expect.objectContaining({
          model: "MiniMax-M2.7",
          stream: true,
          temperature: 0.5,
        })
      );
    });
  });

  describe("embedTextInput", () => {
    test("should delegate to embedder", async () => {
      const llm = new MiniMaxLLM();
      const result = await llm.embedTextInput("test text");
      expect(result).toEqual([0.1, 0.2, 0.3]);
    });
  });

  describe("embedChunks", () => {
    test("should delegate to embedder", async () => {
      const llm = new MiniMaxLLM();
      const result = await llm.embedChunks(["chunk1"]);
      expect(result).toEqual([[0.1, 0.2, 0.3]]);
    });
  });
});
