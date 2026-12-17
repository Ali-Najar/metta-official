from native_meta_common import add_native_onpolicy_args, train_onpolicy_native

if __name__ == "__main__":
    parser = add_native_onpolicy_args(default_algo="varibad")
    args = parser.parse_args()
    train_onpolicy_native("varibad", args)
