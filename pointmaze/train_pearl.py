from native_pearl import add_pearl_args, train_pearl

if __name__ == "__main__":
    parser = add_pearl_args()
    args = parser.parse_args()
    train_pearl(args)
