import os
from stagehand import Stagehand, StagehandConfig

import nest_asyncio
import asyncio
import traceback

# Allow nested loops in async (for environments like Jupyter or already-running loops)
nest_asyncio.apply()


def browser_automation(task_description: str, website_url: str) -> str:
    """Performs automated browser tasks using AI agent capabilities."""

    async def _execute_automation():
        stagehand = None

        # Validate API key early so we fail with a clear message
        api_key = os.getenv("MODEL_API_KEY")
        if not api_key:
            raise RuntimeError("MODEL_API_KEY not set. Set it in your environment before running.")

        try:
            # Use a model name that Stagehand expects in config; keep agent call consistent
            config = StagehandConfig(
                env="BROWSERBASE",
                # prefer fully-qualified model identifier used by Stagehand if supported:
                model_name="google/gemini-2.5-flash",
                self_heal=True,
                system_prompt="You are a browser automation assistant that helps users navigate websites effectively.",
                model_client_options={"apiKey": api_key},
                verbose=1,
            )

            stagehand = Stagehand(config)
            await stagehand.init()

            # Do NOT pass a different / unsupported model string here.
            # Let the StagehandConfig.model_name control the model/client mapping.
            agent = stagehand.agent(
                instructions="You are a helpful web navigation assistant that helps users find information. Do not ask follow-up questions.",
                options={"apiKey": api_key},
            )

            await stagehand.page.goto(website_url)

            agent_result = await agent.execute(
                instruction=task_description,
                max_steps=20,
                auto_screenshot=True,
            )

            result_message = (
                agent_result.message or "No specific result message was provided."
            )
            return f"Browser Automation Tool result:\n{result_message}"

        except Exception:
            # Print full traceback to help diagnose mapping / client errors
            traceback.print_exc()
            raise
        finally:
            if stagehand:
                await stagehand.close()

    # Run async in a sync context
    return asyncio.run(_execute_automation())