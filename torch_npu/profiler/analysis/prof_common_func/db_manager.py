import os
import sqlite3

from ..prof_common_func.constant import Constant, print_warn_msg
from ..prof_common_func.file_manager import FileManager

class DbManager:
    """
    class to manage DB operation
    """
    INSERT_SIZE = 10000
    FETCH_SIZE = 10000
    MAX_ROW_COUNT = 100000000

    def __init__(self, db_path: str):
        self._db_path = db_path
        self._conn = None
        self._cursor = None
        self._create_connect_db()

    def _create_connect_db(self) -> None:
        """
        create and connect database
        """
        FileManager.check_db_file_vaild(self._db_path)        
        
        try:
            self._conn = sqlite3.connect(self._db_path)
        except sqlite3.Error as err:
            raise RuntimeError(f"Falied to connect to db file: {self._db_path}")
        
        try:
            self._curs = self._conn.cursor()
            os.chmod(self._db_path, Constant.FILE_AUTHORITY)
        except sqlite3.Error as err:
            raise RuntimeError(f"Falied to get db connection cursor: {self._db_path}")
        
    def _execute_sql(self, sql: str) -> bool:
        """
        execute sql
        """
        try:
            self._conn.cursor().execute(sql)
            self._conn.commit()
            return True
        except sqlite3.Error:
            return False
    
    def _executemany_sql(self, sql: str, param: any) -> bool:
        """
        executemany sql
        """
        try:
            self._conn.cursor().executemany(sql, param)
            self._conn.commit()
            return True
        except sqlite3.Error:
            return False

    def judge_table_exit(self, table_name: str) -> bool:
        """
        judge table if exit
        """
        try:
            sql = f"SELECT name FROM sqlite_master WHERE type='table' AND name='{table_name}'"
            self._cursor.execute(sql)
            result = self._cursor.fetchone()
            return False if not result else True
        except sqlite3.Error:
            raise RuntimeError(f"Falied to judge table in db file: {self._db_path}")
    
    def create_table_with_headers(self, table_name: str, headers: list) -> None:
        """
        create table
        """
        if self.judge_table_exit(table_name):
            return
        table_headers = ", ".join([f"{col[0]} {col[1]}" for col in headers])
        sql = f"CREATE TABLE {table_name} ({table_headers})"
        if not self._execute_sql(sql):
            raise RuntimeError("Failed to create table in profiler db file")

    def insert_data_into_table(self, table_name: str, data: any) -> None:
        """
        insert data into certain table
        """
        index = 0
        if not data:
            return
        sql = "insert into {table_name} values({value_form})".format(table_name = table_name, value_form="?," * (len(data[0]) - 1) + "?")
        while index < len(data):
            if not self._executemany_sql(sql, data[index:index + self.INSERT_SIZE]):
                raise RuntimeError("Failed to insert data into profiler db file")
            index += self.INSERT_SIZE

    def fetch_data(self, sql: str) -> list:
        """
        fetch 1000 num of data each time to get all data
        """
        data = []
        try:
            self._cursor.execute(sql)
            while True:
                res = self._cursor.fetchmany(self.FETCH_SIZE)
                data += res
                if len(data) > self.MAX_ROW_COUNT:
                    print_warn_msg("The record counts in table exceed the limit!")
                    break
                if len(res) < self.FETCH_SIZE:
                    break
            return data
        except sqlite3.Error:
            return []

    def __dell__(self):
        try:
            self._cur.close()
        except sqlite3.Error:
            raise RuntimeError(f"Falied to close connection cursor for db file: {self._db_path}")
        
        try:
            self._conn.close()
        except sqlite3.Error:
            raise RuntimeError(f"Falied to close connection for db file: {self._db_path}")