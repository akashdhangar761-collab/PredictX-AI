import hashlib, os

def save(password, folder):
    hashlib.md5(password.encode())
    os.system("tar -czf backup.tgz " + folder)
eval(user_input)
