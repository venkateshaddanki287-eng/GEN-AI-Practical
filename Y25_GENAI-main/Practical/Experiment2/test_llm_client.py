"""Tests against an in-process fake server that speaks both the Anthropic and Ollama wire
formats. Run: python -m unittest -v test_llm_client"""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from llm_client import (AnthropicClient, FallbackClient, GeminiClient, LLMClient, LLMError, Message,
                        OllamaClient, create_client)


class FakeHandler(BaseHTTPRequestHandler):
    fail_next: list[int] = []      # status codes to return before succeeding
    last_body: dict = {}
    last_headers: dict = {}

    def log_message(self, *a):
        pass

    def _send(self, status, payload, ctype="application/json"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        FakeHandler.last_body, FakeHandler.last_headers = body, self.headers
        if FakeHandler.fail_next:
            return self._send(FakeHandler.fail_next.pop(0), {"error": "boom"})
        if self.path == "/v1/messages":
            if body["stream"]:
                events = [
                    {"type": "message_start", "message": {"usage": {"input_tokens": 5}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
                    {"type": "message_stop"},
                ]
                sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
                return self._send(200, sse.encode(), "text/event-stream")
            return self._send(200, {
                "model": body["model"], "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Hello from hosted"}],
                "usage": {"input_tokens": 7, "output_tokens": 3}})
        if self.path == "/api/chat":
            if body["stream"]:
                lines = [{"message": {"content": "Hel"}, "done": False},
                         {"message": {"content": "lo"}, "done": False},
                         {"message": {"content": ""}, "done": True, "done_reason": "stop"}]
                return self._send(200, "\n".join(map(json.dumps, lines)).encode(), "application/x-ndjson")
            return self._send(200, {
                "model": body["model"], "done": True, "done_reason": "length",
                "message": {"role": "assistant", "content": "Hello from local"},
                "prompt_eval_count": 9, "eval_count": 4})
        if self.path.startswith("/v1beta/models/"):
            if ":streamGenerateContent" in self.path:
                chunks = [{"candidates": [{"content": {"parts": [{"text": t}]}}]} for t in ("Hel", "lo")]
                sse = "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks)
                return self._send(200, sse.encode(), "text/event-stream")
            return self._send(200, {
                "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello from gemini"}]},
                                "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 2},
                "modelVersion": self.path.split("/")[-1].split(":")[0]})
        self._send(404, {"error": "not found"})


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        FakeHandler.fail_next = []
        self.hosted = AnthropicClient("claude-test", api_key="k", base_url=self.url)
        self.local = OllamaClient("llama-test", base_url=self.url)
        self.gemini = GeminiClient("gemini-test", api_key="g", base_url=self.url)

    def test_both_satisfy_protocol(self):
        for c in (self.hosted, self.gemini, self.local, FallbackClient(self.local)):
            self.assertIsInstance(c, LLMClient)

    def test_same_call_both_providers(self):
        msgs = [Message.system("sys-msg"), Message.user("hi")]
        h = self.hosted.chat(msgs, system="kwarg", max_tokens=50, temperature=0.2, stop=["X"])
        b = FakeHandler.last_body
        self.assertEqual(b["system"], "kwarg\n\nsys-msg")
        self.assertEqual(b["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(b["stop_sequences"], ["X"])
        self.assertEqual(FakeHandler.last_headers["x-api-key"], "k")
        self.assertEqual((h.text, h.finish_reason, h.usage.input_tokens), ("Hello from hosted", "stop", 7))

        l = self.local.chat(msgs, system="kwarg", max_tokens=50, temperature=0.2, stop=["X"])
        b = FakeHandler.last_body
        self.assertEqual(b["messages"][0], {"role": "system", "content": "kwarg\n\nsys-msg"})
        self.assertEqual(b["options"], {"num_predict": 50, "temperature": 0.2, "stop": ["X"]})
        self.assertEqual((l.text, l.finish_reason, l.usage.output_tokens), ("Hello from local", "length", 4))

    def test_gemini(self):
        msgs = [Message.system("sys-msg"), Message.user("hi"), Message.assistant("yo"), Message.user("again")]
        r = self.gemini.chat(msgs, system="kwarg", max_tokens=50, temperature=0.2, stop=["X"])
        b = FakeHandler.last_body
        self.assertEqual(b["systemInstruction"], {"parts": [{"text": "kwarg\n\nsys-msg"}]})
        self.assertEqual([c["role"] for c in b["contents"]], ["user", "model", "user"])
        self.assertEqual(b["generationConfig"], {"maxOutputTokens": 50, "temperature": 0.2, "stopSequences": ["X"]})
        self.assertEqual(FakeHandler.last_headers["x-goog-api-key"], "g")
        self.assertEqual((r.text, r.model, r.finish_reason, r.usage.output_tokens),
                         ("Hello from gemini", "gemini-test", "stop", 2))
        self.assertEqual("".join(self.gemini.stream([Message.user("hi")])), "Hello")

    def test_streaming_both(self):
        self.assertEqual("".join(self.hosted.stream([Message.user("hi")])), "Hello")
        self.assertEqual("".join(self.local.stream([Message.user("hi")])), "Hello")

    def test_retries_then_succeeds(self):
        FakeHandler.fail_next = [529, 503]
        self.assertEqual(self.hosted.chat([Message.user("hi")]).text, "Hello from hosted")

    def test_non_retryable_raises(self):
        FakeHandler.fail_next = [400]
        with self.assertRaises(LLMError) as cm:
            self.hosted.chat([Message.user("hi")])
        self.assertEqual((cm.exception.status, cm.exception.retryable), (400, False))

    def test_fallback_local_down_uses_hosted(self):
        dead = OllamaClient("x", base_url="http://127.0.0.1:1", max_retries=0)
        r = FallbackClient(dead, self.hosted).chat([Message.user("hi")])
        self.assertEqual(r.provider, "anthropic")
        self.assertEqual("".join(FallbackClient(dead, self.local).stream([Message.user("hi")])), "Hello")

    def test_factory(self):
        c = create_client("ollama:llama3.2:3b", base_url=self.url)
        self.assertEqual((c.provider, c.model), ("ollama", "llama3.2:3b"))
        self.assertEqual(create_client("anthropic", api_key="k").model, "claude-sonnet-5-5")
        self.assertEqual(create_client("gemini", api_key="g").provider, "gemini")
        with self.assertRaises(ValueError):
            create_client("nope:model")


if __name__ == "__main__":
    unittest.main()