import os
import sqlite3

from ....utils.path_manager import PathManager
from ..prof_common_func.constant import Constant, print_error_msg
from ..prof_common_func.empty_class import EmptyClass
from ..prof_common_func.file_manager import FileManager

class DbManager:
    """
    class to manage DB operation
    """
    INSERT_SIZE = 10000
    @staticmethod
    def create_connect_db(db_path: str) -> tuple:
        """
        create and connect database
        """
        FileManager.check_input_file_path(db_path)        
        
        try:
            conn = sqlite3.connect(db_path)
        except sqlite3.Error as err:
            print_error_msg(str(err))
            return EmptyClass("empty conn"), EmptyClass("empty curs")
        
        try:
            if isinstance(conn, sqlite3.Connection):
                curs = conn.cursor()
                os.chmod(db_path, Constant.FILE_AUTHORITY)
                return conn, curs
        except sqlite3.Error as err:
            print_error_msg(str(err))
            return EmptyClass("empty conn"), EmptyClass("empty curs")

        return EmptyClass("empty conn"), EmptyClass("empty curs")
    
    @staticmethod
    def destroy_db_connect(conn: sqlite3.Connection, cur: sqlite3.Cursor) -> None:
        """
        destroy the db connect
        """
        try:
            cur.close()
        except sqlite3.Error as err:
            print_error_msg(str(err))
        
        try:
            conn.close()
        except sqlite3.Error as err:
            print_error_msg(str(err))

    @staticmethod
    def judge_table_exit(cursor: sqlite3.Cursor, table_name: str) -> bool:
        """
        judge table if exit
        """
        try:
            cursor.execute("select count(*) from sqlite_master where type='table' and name=?", (table_name,))
            return cursor.fetchall()[0]
        except sqlite3.Error as err:
            print_error_msg(str(err))
            return False
    
    @staticmethod
    def execute_sql(conn: sqlite3.Connection, sql: str, param: any) -> None:
        """
        execute sql commond
        """
        try:
            conn.cursor().executemany(sql, param)
            conn.commit()
        except sqlite3.Error as err:
            print_error_msg(str(err))

    @classmethod
    def insert_data_into_table(cls: any, conn: sqlite3.Connection, table_name: str, data: any) -> None:
        """
        insert data into certain table
        """
        index = 0
        if not data:
            return
        sql = "insert into {table_name} values({value_form})".format(table_name = table_name, value_form="?," * (len(data[0]) - 1) + "?")
        while index < len(data):
            cls.execute_sql(conn, sql, data[index:index + cls.INSERT_SIZE])
            index += cls.INSERT_SIZE

    
    


