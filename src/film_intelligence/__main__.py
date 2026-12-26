"""python -m film_intelligence read | learn | weigh | test | segments | onboard | price | renew | watch | guess | contest | plan | evals | all | serve"""

import argparse
import logging


def main() -> None:
    from . import pipeline

    parser = argparse.ArgumentParser(prog="film_intelligence", description="Which ten films should each member see?")
    parser.add_argument("job", nargs="+", choices=[*pipeline.STEPS, "all", "serve"], help="steps, or the web service")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    if args.job == ["serve"]:
        import uvicorn

        uvicorn.run("film_intelligence.api:app", host=args.host, port=args.port)
        return
    for step in pipeline.STEPS if args.job == ["all"] else args.job:
        pipeline.run(step)


if __name__ == "__main__":
    main()
