import bcrypt

def hash_password(plain_password):
    
    bytes = plain_password.encode('utf-8')
    
    salt = bcrypt.gensalt()
    
    hash= bcrypt.hashpw(bytes,salt)
    
    result = hash.decode('utf-8')
    return result
    
    
    
def verify_password(plain_password,hashed_password):
    bytes_plain_p = plain_password.encode("utf-8")
    bytes_hashed_p = hashed_password.encode("utf-8")
    result = bcrypt.checkpw(bytes_plain_p,bytes_hashed_p)
    
    return result
    
    
    


   
    