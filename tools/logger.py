import os
import sys
import logging
from datetime import datetime
from logging.handlers import RotatingFileHandler

def setup_logger(name, log_dir, timestamp, level=logging.DEBUG, console_output=True):
    # 创建格式化器
    formatter = logging.Formatter(
    '%(name)-19s - %(module)s : %(lineno)-3d - %(levelname)-8s >> %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
    )

    os.makedirs(log_dir, exist_ok=True)

    log_file_name = f"{timestamp}.log"
    log_path = os.path.join(log_dir, log_file_name)

    # 创建文件处理器（自动轮转）
    file_handler = RotatingFileHandler(
        filename=log_path,
        mode='a',
        maxBytes=0,  # 每个文件最大字节数，0表示不限制
        backupCount=5,
        encoding='utf-8'
    )
    file_handler.setFormatter(formatter)

    # 控制台处理器（带ANSI颜色）

    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(file_handler)

    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(ColorFormatter())
        logger.addHandler(console_handler)

    return logger



class ColorFormatter(logging.Formatter):
    # ANSI颜色代码
    COLORS = {
        'DEBUG': '\033[94m',     # 蓝色
        'INFO': '',              # 默认颜色
        'WARNING': '\033[93m',   # 黄色
        'ERROR': '\033[91m',     # 红色
        'CRITICAL': '\033[91m',  # 红色
        'RESET': '\033[0m'
    }

    def format(self, record):
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        message = super().format(record)
        return f"{color}{message}{self.COLORS['RESET']}"



# 使用案例
if __name__ == '__main__':

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 设置日志记录器，输出到控制台和文件
    logs_with_file_and_console = setup_logger(name="File and Console", log_dir="../logs", timestamp=timestamp, level=logging.DEBUG)

    logs_with_file_and_console.info("This is an info message.")         # 白色
    logs_with_file_and_console.warning("This is a warning message.")    # 黄色
    logs_with_file_and_console.debug("This is an error message.")       # 蓝色
    logs_with_file_and_console.error("Critical error logged.")          # 红色



    # 设置日志记录器，只记录到文件，不输出到控制台
    logs_with_file = setup_logger(name="Only File", log_dir="../logs", console_output=False, timestamp=timestamp, level=logging.DEBUG)

    logs_with_file.info("This info message will only appear in the log file.")      # 白色
    logs_with_file.debug("This debug message will only appear in the log file.")    # 蓝色