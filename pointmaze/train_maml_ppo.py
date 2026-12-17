from native_maml_ppo import add_maml_args, train_maml_ppo

if __name__ == "__main__":
    parser = add_maml_args()
    args = parser.parse_args()
    train_maml_ppo(args)
