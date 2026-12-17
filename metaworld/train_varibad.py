from varibad_ppo import add_varibad_args, train_varibad

if __name__ == "__main__":
    parser = add_varibad_args()
    args = parser.parse_args()
    train_varibad(args)
