"""
LLM-Based Intent & Entity Extraction Pipeline
Implements Zero-shot, Few-shot, and Chain-of-Thought prompting strategies
"""

import json
import re
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class LLMResult:
    """Container for LLM inference results"""
    intent: str
    entities: List[Dict]
    raw_response: str
    latency_ms: float
    tokens_used: int
    strategy: str
    success: bool
    error: Optional[str] = None
    
    def __getitem__(self, key):
        """Make LLMResult subscriptable for notebook compatibility"""
        return getattr(self, key)
    
    def get(self, key, default=None):
        """Get method for dictionary-like access"""
        return getattr(self, key, default)


class PromptTemplates:
    """Prompt templates for different strategies"""
    
    # Class attributes for notebook compatibility
    ZERO_SHOT = """Analyze the following customer query and extract the intent and entities.

Query: "{query}"

Respond ONLY with valid JSON in this exact format:
{{"intent": "<intent_name>", "entities": [{{"text": "<entity_text>", "type": "<entity_type>"}}]}}

If no entities are found, use an empty list: {{"intent": "<intent_name>", "entities": []}}"""

    FEW_SHOT = """Analyze customer queries to extract intent and entities.

Example 1:
Query: "Show me red Nike shoes under $100"
Output: {{"intent": "search_product", "entities": [{{"text": "red", "type": "COLOR"}}, {{"text": "Nike", "type": "BRAND"}}, {{"text": "shoes", "type": "PRODUCT_NAME"}}, {{"text": "$100", "type": "PRICE"}}]}}

Example 2:
Query: "Where is my order #12345"
Output: {{"intent": "track_order", "entities": [{{"text": "#12345", "type": "ORDER_ID"}}]}}

Example 3:
Query: "Cancel my order placed yesterday"
Output: {{"intent": "cancel_order", "entities": [{{"text": "yesterday", "type": "DATE"}}]}}

Now analyze:
Query: "{query}"
Output:"""

    CHAIN_OF_THOUGHT = """Analyze this e-commerce customer query step by step.

Query: "{query}"

Step 1: Identify the primary action/intent
- What does the customer want to do? (search for products, track order, cancel, return, payment issue, apply coupon, check availability, or shipping info)

Step 2: Extract specific details (entities)
- Are there any product names, order IDs, prices, colors, sizes, brands, dates, quantities, payment methods, coupon codes, or locations?

Step 3: Classify each entity by type

Step 4: Provide the final structured output

FINAL: {{"intent": "<intent>", "entities": [{{"text": "<text>", "type": "<type>"}}]}}"""

    JSON_MODE = """Extract intent and entities from this e-commerce query.

Query: "{query}"

Instructions:
- intent: one of [search_product, track_order, cancel_order, return_request, payment_issue, apply_coupon, check_availability, shipping_info]
- entities: list of objects with "text" (exact text from query) and "type" (entity category)

Respond with ONLY valid JSON:"""
    
    SYSTEM_PROMPT = """You are an e-commerce customer service AI assistant. Your task is to analyze customer queries and extract:
1. The user's intent (what they want to do)
2. Named entities (specific details mentioned)

Valid Intents: search_product, track_order, cancel_order, return_request, payment_issue, apply_coupon, check_availability, shipping_info

Valid Entity Types: PRODUCT_NAME, ORDER_ID, PRICE, COLOR, SIZE, BRAND, DATE, QUANTITY, PAYMENT_METHOD, COUPON_CODE, LOCATION, TIME_PERIOD"""

    ZERO_SHOT_TEMPLATE = """Analyze the following customer query and extract the intent and entities.

Query: "{query}"

Respond ONLY with valid JSON in this exact format:
{{"intent": "<intent_name>", "entities": [{{"text": "<entity_text>", "type": "<entity_type>"}}]}}

If no entities are found, use an empty list: {{"intent": "<intent_name>", "entities": []}}"""

    FEW_SHOT_TEMPLATE = """Analyze customer queries to extract intent and entities.

Example 1:
Query: "Show me red Nike shoes under $100"
Output: {{"intent": "search_product", "entities": [{{"text": "red", "type": "COLOR"}}, {{"text": "Nike", "type": "BRAND"}}, {{"text": "shoes", "type": "PRODUCT_NAME"}}, {{"text": "$100", "type": "PRICE"}}]}}

Example 2:
Query: "Where is my order #12345"
Output: {{"intent": "track_order", "entities": [{{"text": "#12345", "type": "ORDER_ID"}}]}}

Example 3:
Query: "Cancel my order placed yesterday"
Output: {{"intent": "cancel_order", "entities": [{{"text": "yesterday", "type": "DATE"}}]}}

Example 4:
Query: "Apply coupon code SAVE20"
Output: {{"intent": "apply_coupon", "entities": [{{"text": "SAVE20", "type": "COUPON_CODE"}}]}}

Example 5:
Query: "My credit card was charged twice"
Output: {{"intent": "payment_issue", "entities": [{{"text": "credit card", "type": "PAYMENT_METHOD"}}]}}

Now analyze:
Query: "{query}"
Output:"""

    CHAIN_OF_THOUGHT_TEMPLATE = """Analyze this e-commerce customer query step by step.

Query: "{query}"

Step 1: Identify the primary action/intent
- What does the customer want to do? (search for products, track order, cancel, return, payment issue, apply coupon, check availability, or shipping info)

Step 2: Extract specific details (entities)
- Are there any product names mentioned?
- Are there any order IDs (#, ORD-, numbers)?
- Are there any prices ($, dollars)?
- Are there any colors, sizes, or brands?
- Are there any dates or time periods?
- Are there any locations?
- Are there any coupon codes?
- Are there any payment methods?

Step 3: Classify each entity by type
- PRODUCT_NAME, ORDER_ID, PRICE, COLOR, SIZE, BRAND, DATE, QUANTITY, PAYMENT_METHOD, COUPON_CODE, LOCATION, TIME_PERIOD

Step 4: Provide the final structured output

Think through each step, then provide your final answer as:
FINAL: {{"intent": "<intent>", "entities": [{{"text": "<text>", "type": "<type>"}}]}}"""

    JSON_MODE_TEMPLATE = """Extract intent and entities from this e-commerce query.

Query: "{query}"

Instructions:
- intent: one of [search_product, track_order, cancel_order, return_request, payment_issue, apply_coupon, check_availability, shipping_info]
- entities: list of objects with "text" (exact text from query) and "type" (entity category)

Respond with ONLY valid JSON:"""


class OutputParser:
    """Robust output parser for LLM responses"""
    
    VALID_INTENTS = {
        "search_product", "track_order", "cancel_order", "return_request",
        "payment_issue", "apply_coupon", "check_availability", "shipping_info"
    }
    
    VALID_ENTITIES = {
        "PRODUCT_NAME", "ORDER_ID", "PRICE", "COLOR", "SIZE", "BRAND",
        "DATE", "QUANTITY", "PAYMENT_METHOD", "COUPON_CODE", "LOCATION", "TIME_PERIOD"
    }
    
    @classmethod
    def parse(cls, raw_response: str, original_query: str) -> Tuple[str, List[Dict], bool, Optional[str]]:
        """
        Parse LLM output with graceful error handling
        Returns: (intent, entities, success, error_message)
        """
        try:
            # Try to find JSON in response
            json_patterns = [
                r'FINAL:\s*(\{.*?\})',  # Chain-of-thought format
                r'Output:\s*(\{.*?\})',  # Few-shot format
                r'(\{[^{}]*"intent"[^{}]*"entities"[^{}]*\})',  # General JSON
                r'(\{.*?\})',  # Any JSON object
            ]
            
            result = None
            for pattern in json_patterns:
                matches = re.findall(pattern, raw_response, re.DOTALL | re.IGNORECASE)
                if matches:
                    for match in matches:
                        try:
                            # Clean the match
                            cleaned = match.strip()
                            cleaned = re.sub(r',\s*}', '}', cleaned)  # Remove trailing commas
                            cleaned = re.sub(r',\s*]', ']', cleaned)
                            result = json.loads(cleaned)
                            if "intent" in result:
                                break
                        except json.JSONDecodeError:
                            continue
                    if result and "intent" in result:
                        break
            
            if not result:
                return "unknown", [], False, "No valid JSON found in response"
            
            # Validate and clean intent
            intent = result.get("intent", "unknown").lower().strip()
            if intent not in cls.VALID_INTENTS:
                # Try to match partial intent names
                for valid_intent in cls.VALID_INTENTS:
                    if valid_intent in intent or intent in valid_intent:
                        intent = valid_intent
                        break
                else:
                    intent = "unknown"
            
            # Validate and clean entities
            entities = result.get("entities", [])
            if not isinstance(entities, list):
                entities = []
            
            valid_entities = []
            for ent in entities:
                if isinstance(ent, dict) and "text" in ent and "type" in ent:
                    ent_type = ent["type"].upper().strip()
                    ent_text = str(ent["text"]).strip()
                    
                    # Validate entity type
                    if ent_type in cls.VALID_ENTITIES:
                        # Validate entity text exists in original query
                        if ent_text.lower() in original_query.lower():
                            valid_entities.append({
                                "text": ent_text,
                                "type": ent_type
                            })
            
            return intent, valid_entities, True, None
            
        except Exception as e:
            return "unknown", [], False, str(e)


class LLMIntentEntityExtractor:
    """
    LLM-based Intent and Entity Extraction
    Supports multiple prompting strategies
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-3.5-turbo", model_name: str = None):
        """
        Initialize the LLM extractor
        Args:
            api_key: OpenAI API key (if None, uses mock responses for testing)
            model: Model name to use
            model_name: Alternative parameter for model (for compatibility)
        """
        self.api_key = api_key
        self.model = model_name if model_name else model
        self.templates = PromptTemplates()
        self.parser = OutputParser()
        
        # Try to import openai
        self.openai_available = False
        if api_key:
            try:
                import openai
                openai.api_key = api_key
                self.openai = openai
                self.openai_available = True
            except ImportError:
                print("OpenAI package not installed. Using mock responses.")
    
    def _call_llm(self, prompt: str, system_prompt: str = None) -> Tuple[str, float, int]:
        """
        Call LLM API or return mock response
        Returns: (response_text, latency_ms, tokens_used)
        """
        start_time = time.time()
        
        if self.openai_available:
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                response = self.openai.ChatCompletion.create(
                    model=self.model,
                    messages=messages,
                    temperature=0,
                    max_tokens=500
                )
                
                latency = (time.time() - start_time) * 1000
                text = response['choices'][0]['message']['content']
                tokens = response['usage']['total_tokens']
                
                return text, latency, tokens
                
            except Exception as e:
                return f"Error: {str(e)}", (time.time() - start_time) * 1000, 0
        else:
            # Mock response for testing without API key
            time.sleep(0.1)  # Simulate latency
            latency = (time.time() - start_time) * 1000
            
            # Return a simple mock response
            mock_response = '{"intent": "search_product", "entities": []}'
            return mock_response, latency, 50
    
    def zero_shot(self, query: str) -> LLMResult:
        """Zero-shot prompting strategy"""
        prompt = self.templates.ZERO_SHOT_TEMPLATE.format(query=query)
        raw_response, latency, tokens = self._call_llm(
            prompt, 
            self.templates.SYSTEM_PROMPT
        )
        
        intent, entities, success, error = self.parser.parse(raw_response, query)
        
        return LLMResult(
            intent=intent,
            entities=entities,
            raw_response=raw_response,
            latency_ms=latency,
            tokens_used=tokens,
            strategy="zero_shot",
            success=success,
            error=error
        )
    
    def few_shot(self, query: str) -> LLMResult:
        """Few-shot prompting strategy with examples"""
        prompt = self.templates.FEW_SHOT_TEMPLATE.format(query=query)
        raw_response, latency, tokens = self._call_llm(
            prompt,
            self.templates.SYSTEM_PROMPT
        )
        
        intent, entities, success, error = self.parser.parse(raw_response, query)
        
        return LLMResult(
            intent=intent,
            entities=entities,
            raw_response=raw_response,
            latency_ms=latency,
            tokens_used=tokens,
            strategy="few_shot",
            success=success,
            error=error
        )
    
    def chain_of_thought(self, query: str) -> LLMResult:
        """Chain-of-thought prompting strategy"""
        prompt = self.templates.CHAIN_OF_THOUGHT_TEMPLATE.format(query=query)
        raw_response, latency, tokens = self._call_llm(
            prompt,
            self.templates.SYSTEM_PROMPT
        )
        
        intent, entities, success, error = self.parser.parse(raw_response, query)
        
        return LLMResult(
            intent=intent,
            entities=entities,
            raw_response=raw_response,
            latency_ms=latency,
            tokens_used=tokens,
            strategy="chain_of_thought",
            success=success,
            error=error
        )
    
    def json_mode(self, query: str) -> LLMResult:
        """JSON mode prompting (structured output)"""
        prompt = self.templates.JSON_MODE_TEMPLATE.format(query=query)
        raw_response, latency, tokens = self._call_llm(
            prompt,
            self.templates.SYSTEM_PROMPT
        )
        
        intent, entities, success, error = self.parser.parse(raw_response, query)
        
        return LLMResult(
            intent=intent,
            entities=entities,
            raw_response=raw_response,
            latency_ms=latency,
            tokens_used=tokens,
            strategy="json_mode",
            success=success,
            error=error
        )
    
    def extract(self, query: str, strategy: str = "few_shot") -> LLMResult:
        """
        Extract intent and entities using specified strategy
        Args:
            query: User query text
            strategy: One of 'zero_shot', 'few_shot', 'chain_of_thought', 'json_mode'
        """
        strategies = {
            "zero_shot": self.zero_shot,
            "few_shot": self.few_shot,
            "chain_of_thought": self.chain_of_thought,
            "json_mode": self.json_mode
        }
        
        if strategy not in strategies:
            raise ValueError(f"Unknown strategy: {strategy}. Choose from {list(strategies.keys())}")
        
        return strategies[strategy](query)
    
    def benchmark_strategies(self, queries: List[str]) -> Dict:
        """
        Benchmark all strategies on a list of queries
        Returns metrics for each strategy
        """
        results = {
            "zero_shot": {"latencies": [], "tokens": [], "successes": []},
            "few_shot": {"latencies": [], "tokens": [], "successes": []},
            "chain_of_thought": {"latencies": [], "tokens": [], "successes": []},
            "json_mode": {"latencies": [], "tokens": [], "successes": []}
        }
        
        for query in queries:
            for strategy in results.keys():
                result = self.extract(query, strategy)
                results[strategy]["latencies"].append(result.latency_ms)
                results[strategy]["tokens"].append(result.tokens_used)
                results[strategy]["successes"].append(result.success)
        
        # Calculate summary statistics
        summary = {}
        for strategy, metrics in results.items():
            summary[strategy] = {
                "mean_latency_ms": sum(metrics["latencies"]) / len(metrics["latencies"]),
                "mean_tokens": sum(metrics["tokens"]) / len(metrics["tokens"]),
                "success_rate": sum(metrics["successes"]) / len(metrics["successes"]),
                "total_queries": len(queries)
            }
        
        return summary


# Failure mode documentation
FAILURE_MODES = """
## LLM Failure Modes and Mitigations

### 1. Hallucinated Entities
- **Problem**: LLM generates entities not present in the original query
- **Example**: Query "find shoes" → entities include "Nike" (not mentioned)
- **Mitigation**: Validate entity text against original query

### 2. Invalid Intent Classification
- **Problem**: LLM returns intent not in the valid schema
- **Example**: Returns "buy_product" instead of "search_product"
- **Mitigation**: Fuzzy matching to closest valid intent, fallback to "unknown"

### 3. Malformed JSON
- **Problem**: LLM generates invalid JSON syntax
- **Example**: Missing quotes, trailing commas, unclosed brackets
- **Mitigation**: Multiple regex patterns, JSON cleaning, fallback parsing

### 4. Inconsistent Output Format
- **Problem**: LLM varies output structure across queries
- **Example**: Sometimes uses "entity_type" instead of "type"
- **Mitigation**: Flexible parsing, normalize field names

### 5. Over-extraction
- **Problem**: LLM tags common words as entities
- **Example**: "the" tagged as PRODUCT_NAME
- **Mitigation**: Entity type validation, minimum token length

### 6. Under-extraction
- **Problem**: LLM misses obvious entities
- **Example**: Doesn't extract order ID "#12345"
- **Mitigation**: Post-processing with regex patterns for common entity formats

### 7. Context Confusion
- **Problem**: LLM confuses similar intents
- **Example**: "track order" vs "check availability"
- **Mitigation**: Clear prompt instructions, more examples in few-shot
"""


if __name__ == "__main__":
    # Test without API key (mock mode)
    extractor = LLMIntentEntityExtractor(api_key=None)
    
    test_queries = [
        "Show me red Nike shoes under $100",
        "Where is my order #12345",
        "Cancel my laptop order",
        "Apply coupon code SAVE20"
    ]
    
    print("Testing LLM Pipeline (Mock Mode)")
    print("=" * 50)
    
    for query in test_queries:
        result = extractor.extract(query, strategy="few_shot")
        print(f"\nQuery: {query}")
        print(f"Intent: {result.intent}")
        print(f"Entities: {result.entities}")
        print(f"Latency: {result.latency_ms:.2f}ms")
        print(f"Success: {result.success}")
