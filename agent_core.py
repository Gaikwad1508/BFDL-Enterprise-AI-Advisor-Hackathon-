import os
import time
import re
from groq import Groq
from dotenv import load_dotenv
from business_logic import get_customer_profile

load_dotenv()

class HackathonAgent:
    def __init__(self):
        # Groq client initialization
        self.client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        self.model_name = "llama-3.3-70b-versatile"  # Ultra-fast, high-reasoning model on Groq

    def rewrite_query(self, user_query, chat_history):
        """
        Reformulates follow-up user queries into standalone search queries using conversation context.
        """
        if not chat_history:
            return user_query

        # Build concise conversation memory
        history_str = ""
        for msg in chat_history[-4:]:  # Keep last 4 turns for low latency
            history_str += f"{msg['role'].upper()}: {msg['content']}\n"

        prompt = f"""Given the following conversation history and a follow-up question, rephrase the follow-up question to be a self-contained search query.
Do NOT answer the question, just reformulate it.

CONVERSATION HISTORY:
{history_str}

FOLLOW-UP QUESTION: {user_query}

STANDALONE QUERY:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=100
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"[WARNING] Query Rewrite Failed: {e}")
            return user_query

    def generate_response(self, user_query, business_context, chat_history, mobile_no=None):
        """
        Main Agent Execution Loop:
        1. Fetches Customer Loan Profile & Cross-Sell Eligibility (from Pandas CSV engine).
        2. Injects Mutual Fund Factsheet Context (from FAISS RAG).
        3. Measures Latency & Token Telemetry for UI Observability.
        """
        start_time = time.time()
        
        # 1. Customer Profile & Cross-Sell Rule Engine Check
        customer_data = ""
        is_good_customer = False
        if mobile_no:
            customer_data, is_good_customer = get_customer_profile(mobile_no)

        # 2. Construct Grounded System Instructions
        system_instruction = """You are the official Conversational AI Assistant for Bajaj FinServ Direct Limited (BFDL).
Your primary duty is to provide helpful, transparent, and accurate guidance regarding customer loan accounts and Bajaj AMC Mutual Fund products.

STRICT COMPLIANCE RULES:
1. For loan account questions (EMI, balance, status, tenure), rely strictly on the provided CUSTOMER LOAN ACCOUNT DATA.
2. For mutual fund questions (risk, objective, expense ratio, exit load), rely STRICTLY on the provided MUTUAL FUND FACTSHEET CONTEXT.
3. If factual information is missing from both the Loan Data and the Factsheet, explicitly state:
   "⚠️ Action Required: Requires Manual Human Review - Details not present in official system records."
4. Do NOT use internet knowledge or invent numbers, interest rates, or fund returns.
"""

        # 3. Dynamic Business Rule: Cross-Sell Directive
        if is_good_customer:
            system_instruction += """
BUSINESS DIRECTION [ELIGIBLE FOR CROSS-SELL]:
The authenticated customer has an excellent repayment track record (0 late payments) and strong credit standing.
After fully answering their specific question, politely and seamlessly offer a relevant Bajaj AMC Mutual Fund pitch as a wealth-building opportunity.
"""
        else:
            system_instruction += """
BUSINESS DIRECTION [STANDARD CUSTOMER]:
Do NOT offer any mutual fund cross-sell pitches. Focus strictly and exclusively on answering their loan account questions.
"""

        # 4. Assemble Complete Prompt Context
        user_prompt_content = f"""
{customer_data}

--- MUTUAL FUND FACTSHEET CONTEXT (SOURCE OF TRUTH) ---
{business_context}

--- USER QUESTION ---
{user_query}
"""

        messages = [
            {"role": "system", "content": system_instruction}
        ]

        # Append previous chat turns for conversational continuity
        for msg in chat_history[-4:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": user_prompt_content})

        try:
            # Execute Groq Inference
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.2,
                max_tokens=1000
            )

            response_text = completion.choices[0].message.content.strip()
            
            # 5. Measure Observability & Performance Metrics
            end_time = time.time()
            latency_ms = round((end_time - start_time) * 1000, 2)
            
            # Token Usage Telemetry
            usage = completion.usage
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0
            
            # Estimated Groq API Cost Calculation (approx $0.59 / 1M tokens for LLaMA 3.3 70B)
            estimated_cost_usd = round((total_tokens / 1_000_000) * 0.59, 6)

            telemetry = {
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "estimated_cost_usd": estimated_cost_usd,
                "is_good_customer": is_good_customer
            }

            return response_text, telemetry

        except Exception as e:
            end_time = time.time()
            return f"System Error: Unable to process request. ({str(e)})", {
                "latency_ms": round((end_time - start_time) * 1000, 2),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "is_good_customer": False
            }