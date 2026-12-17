from native_amago import add_amago_args, train_amago

if __name__ == "__main__":
    parser = add_amago_args()
    args = parser.parse_args()
    train_amago(args)
