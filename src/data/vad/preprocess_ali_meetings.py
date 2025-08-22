import json
import src.data.vad.preprocess_ai_shell_4 as ai_shell_4


if __name__ == "__main__":
    args = ai_shell_4.parse_args()
    print(json.dumps(vars(args), indent=2))
    ai_shell_4.main(args)
