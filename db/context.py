from langchain_community.utilities import SQLDatabase

class DatabaseContext:
    def __init__(self, connection_string):
        self.connection_string = connection_string
        self.db = None

    def connect(self):
        self.db = SQLDatabase.from_uri(self.connection_string)
        print("Database connection established successfully.")

    def get_connection(self):
        if not self.db:
            return self.connect()
        return self.db

    def execute_query(self, query):
        if not self.db:
            raise Exception("Database connection is not established.")
        result = self.db.run(query)
        return result
    
    def get_table_names(self):
        return self.get_connection().get_table_names()

    def get_table_info(self, table_names=None):
        return self.get_connection().get_table_info(table_names=table_names)
    
    def dialect(self):
        return self.get_connection().dialect