"""
strip.py — generate a student version of a Python source file.

Usage:
    python strip.py <input_file> <output_file>

The script reads <input_file> and writes a stripped version to <output_file>,
transforming instructor/solution source into a student-facing file using the
following annotation conventions (all placed in single-line # comments):

  @SOLUTION_START / @SOLUTION_END
      Lines between these markers are removed entirely from the student
      version.  Use this to wrap correct implementations that students must
      write themselves.

  @STUDENT_START / @STUDENT_END
      Lines between these markers are kept in the instructor/solution file
      as comments (prefixed with "# ") but are uncommented in the student
      version.  Use this to provide stub code (e.g. a placeholder
      exception) that is dormant in the solution but active for
      students.

  @SOLUTION_ONLY  (must appear in the first 5 lines of the file)
      Marks a file that should not be distributed to students at all.
      The script skips the file and produces no output.

Example (instructor source):
    # @SOLUTION_START
    explored = dict();   # <-- removed from student version
    # @SOLUTION_END
    # @STUDENT_START
    # raise NotImplementedError("not implemented");  # <-- uncommented for students
    # @STUDENT_END
"""

import sys, re
from pathlib import Path

def make_student(path_in, path_out):
    SOLUTION    = re.compile(r'#\s*@SOLUTION_(START|END)')
    STUDENT     = re.compile(r'#\s*@STUDENT_(START|END)')
    SOL_ONLY    = re.compile(r'#\s*@SOLUTION_ONLY')

    in_solution = False
    in_student  = False
    out_lines   = []

    with open(path_in, encoding='utf-8') as f:
        lines = f.readlines()

    # If the file is solution-only, don't produce a student version
    if any(SOL_ONLY.search(line) for line in lines[:5]):
        print(f"Skipping (solution only): {path_in}")
        return

    for line in lines:
        m_sol = SOLUTION.search(line)
        m_stu = STUDENT.search(line)
        if m_sol:
            in_solution = (m_sol.group(1) == 'START')
        elif m_stu:
            in_student = (m_stu.group(1) == 'START')
        elif in_solution:
            pass
        elif in_student:
            # Uncomment the line: strip the leading "# " (preserving indentation)
            out_lines.append(re.sub(r'^(\s*)# ?', r'\1', line))
        else:
            out_lines.append(line)

    Path(path_out).parent.mkdir(parents=True, exist_ok=True)
    with open(path_out, 'w', encoding='utf-8') as f:
        f.writelines(out_lines)
    print(f"Generated: {path_out}")


if __name__ == '__main__':
    make_student(sys.argv[1], sys.argv[2])
