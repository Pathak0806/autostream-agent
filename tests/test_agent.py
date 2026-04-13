import sys
import os
import json
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestRAG(unittest.TestCase):

    def test_retrieves_pro_plan(self):
        from agent.rag import retrieve
        result = retrieve("pro plan")
        self.assertIn("Pro Plan", result)
        self.assertIn("79", result)

    def test_retrieves_basic_plan(self):
        from agent.rag import retrieve
        result = retrieve("basic plan pricing")
        self.assertIn("Basic Plan", result)
        self.assertIn("29", result)

    def test_retrieves_refund_policy(self):
        from agent.rag import retrieve
        result = retrieve("refund policy")
        self.assertIn("7 days", result)

    def test_no_results_fallback(self):
        from agent.rag import retrieve
        result = retrieve("pizza recipe")
        self.assertIn("No specific information", result)

class TestIntentClassifier(unittest.TestCase):

    def _mock_llm(self, text):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content=text)
        return mock_llm

    def test_greeting(self):
        from agent.intents import classify_intent
        self.assertEqual(classify_intent("Hi!", self._mock_llm("greeting")), "greeting")

    def test_query(self):
        from agent.intents import classify_intent
        self.assertEqual(classify_intent("What is Pro plan?", self._mock_llm("query")), "query")

    def test_high_intent(self):
        from agent.intents import classify_intent
        self.assertEqual(classify_intent("I want to sign up!", self._mock_llm("high_intent")), "high_intent")

class TestLeadCaptureTool(unittest.TestCase):

    def test_successful_capture(self):
        from agent.tools import mock_lead_capture
        result = mock_lead_capture.invoke({
            "name": "Alex Johnson",
            "email": "alex@gmail.com",
            "platform": "YouTube"
        })
        self.assertIn("successfully", result.lower())

    def test_empty_name_fails(self):
        from agent.tools import mock_lead_capture
        result = mock_lead_capture.invoke({
            "name": "",
            "email": "test@example.com",
            "platform": "Instagram"
        })
        self.assertIn("ERROR", result)

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  AutoStream Agent — Test Suite")
    print("=" * 50 + "\n")
    unittest.main(verbosity=2)