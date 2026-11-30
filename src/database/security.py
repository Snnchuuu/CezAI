import bcrypt


def hash_password(plain_password):
    plain_password_bytes = plain_password.encode("utf-8")
    salt = bcrypt.gensalt()
    hashed_password = bcrypt.hashpw(plain_password_bytes, salt)
    return hashed_password.decode("utf-8")


def verify_password(plain_password, hashed_password):
    plain_password_bytes = plain_password.encode("utf-8")
    hashed_password_bytes = hashed_password.encode("utf-8")
    return bcrypt.checkpw(plain_password_bytes, hashed_password_bytes)






