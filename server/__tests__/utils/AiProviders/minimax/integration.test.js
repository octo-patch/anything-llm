/* eslint-env jest, node */

describe("MiniMax provider integration", () => {
  const originalEnv = process.env;

  beforeEach(() => {
    process.env = {
      ...originalEnv,
      MINIMAX_API_KEY: "test-api-key",
      MINIMAX_MODEL_PREF: "MiniMax-M2.7",
    };
  });

  afterEach(() => {
    process.env = originalEnv;
  });

  describe("getLLMProvider", () => {
    test("should return MiniMaxLLM instance for minimax provider", () => {
      jest.resetModules();
      const { getLLMProvider } = require("../../../../utils/helpers");
      const provider = getLLMProvider({
        provider: "minimax",
        model: "MiniMax-M2.7",
      });
      expect(provider.constructor.name).toBe("MiniMaxLLM");
      expect(provider.model).toBe("MiniMax-M2.7");
    });
  });

  describe("SUPPORT_CUSTOM_MODELS", () => {
    test("should include minimax in supported models list", () => {
      const {
        SUPPORT_CUSTOM_MODELS,
      } = require("../../../../utils/helpers/customModels");
      expect(SUPPORT_CUSTOM_MODELS).toContain("minimax");
    });
  });

  describe("model map", () => {
    test("should have MiniMax entries in legacy model map", () => {
      const legacyMap = require("../../../../utils/AiProviders/modelMap/legacy");
      expect(legacyMap).toHaveProperty("minimax");
      expect(legacyMap.minimax["MiniMax-M2.7"]).toBe(1000000);
      expect(legacyMap.minimax["MiniMax-M2.7-highspeed"]).toBe(1000000);
      expect(legacyMap.minimax["MiniMax-M2.5"]).toBe(204000);
      expect(legacyMap.minimax["MiniMax-M2.5-highspeed"]).toBe(204000);
    });
  });
});
